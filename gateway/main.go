// Gateway: the public entry point for surrogate forecasts. It forwards /predict to the Python model
// server with a timeout and one retry, tags every request with an ID, and exposes /metrics
// (request count, errors, alerts, latency buckets) so the service can be monitored in production.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

var buckets = []float64{5, 10, 25, 50, 100, 250, 1000} // milliseconds

type Metrics struct {
	Requests, Errors, Alerts atomic.Int64
	mu                       sync.Mutex
	counts                   []int64
}

func NewMetrics() *Metrics { return &Metrics{counts: make([]int64, len(buckets)+1)} }

func (m *Metrics) Observe(ms float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i, b := range buckets {
		if ms <= b {
			m.counts[i]++
			return
		}
	}
	m.counts[len(buckets)]++
}

func (m *Metrics) Write(w io.Writer) {
	fmt.Fprintf(w, "gateway_requests_total %d\ngateway_errors_total %d\ngateway_alerts_total %d\n",
		m.Requests.Load(), m.Errors.Load(), m.Alerts.Load())
	m.mu.Lock()
	defer m.mu.Unlock()
	var cum int64
	for i, b := range buckets {
		cum += m.counts[i]
		fmt.Fprintf(w, "gateway_latency_ms_bucket{le=\"%g\"} %d\n", b, cum)
	}
	fmt.Fprintf(w, "gateway_latency_ms_bucket{le=\"+Inf\"} %d\n", cum+m.counts[len(buckets)])
}

type Gateway struct {
	Backend string
	Timeout time.Duration
	Client  *http.Client
	M       *Metrics
	seq     atomic.Int64
}

func (g *Gateway) forward(ctx context.Context, body []byte, id string) (*http.Response, error) {
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ { // one retry on network error or 5xx
		c, cancel := context.WithTimeout(ctx, g.Timeout)
		req, _ := http.NewRequestWithContext(c, http.MethodPost, g.Backend+"/predict", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-ID", id)
		resp, err := g.Client.Do(req)
		if err == nil && resp.StatusCode < 500 {
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			cancel()
			resp.Body = io.NopCloser(bytes.NewReader(b))
			return resp, nil
		}
		if err == nil {
			resp.Body.Close()
			lastErr = fmt.Errorf("backend status %d", resp.StatusCode)
		} else {
			lastErr = err
		}
		cancel()
	}
	return nil, lastErr
}

func (g *Gateway) Predict(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	g.M.Requests.Add(1)
	id := fmt.Sprintf("req-%d", g.seq.Add(1))
	w.Header().Set("X-Request-ID", id)
	body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil || r.Method != http.MethodPost {
		g.M.Errors.Add(1)
		http.Error(w, "POST a JSON body", http.StatusBadRequest)
		return
	}
	resp, err := g.forward(r.Context(), body, id)
	g.M.Observe(float64(time.Since(start).Microseconds()) / 1000)
	if err != nil {
		g.M.Errors.Add(1)
		log.Printf("%s backend unavailable: %v", id, err)
		http.Error(w, `{"error":"model backend unavailable","action":"run physics simulator"}`, http.StatusBadGateway)
		return
	}
	b, _ := io.ReadAll(resp.Body)
	var out map[string]any
	if json.Unmarshal(b, &out) == nil && out["alert"] == true {
		g.M.Alerts.Add(1)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	w.Write(b)
}

func (g *Gateway) Routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/predict", g.Predict)
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) { g.M.Write(w) })
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok")) })
	return mux
}

func main() {
	backend := os.Getenv("MODEL_URL")
	if backend == "" {
		backend = "http://localhost:8000"
	}
	g := &Gateway{Backend: backend, Timeout: 2 * time.Second, Client: &http.Client{}, M: NewMetrics()}
	log.Printf("gateway on :8080 -> %s", backend)
	log.Fatal(http.ListenAndServe(":8080", g.Routes()))
}

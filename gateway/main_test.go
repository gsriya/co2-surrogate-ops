package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func newGW(url string) *Gateway {
	return &Gateway{Backend: url, Timeout: 200 * time.Millisecond, Client: &http.Client{}, M: NewMetrics()}
}

func TestForwardsAndCountsAlerts(t *testing.T) {
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Request-ID") == "" {
			t.Error("missing request id")
		}
		w.Write([]byte(`{"model_version":"abc","alert":true}`))
	}))
	defer be.Close()
	g := newGW(be.URL)
	rec := httptest.NewRecorder()
	g.Predict(rec, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{}`)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "abc") {
		t.Fatalf("got %d %s", rec.Code, rec.Body.String())
	}
	if g.M.Alerts.Load() != 1 || g.M.Requests.Load() != 1 {
		t.Fatal("metrics not counted")
	}
}

func TestRetriesOnceThenSucceeds(t *testing.T) {
	var n atomic.Int32
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if n.Add(1) == 1 {
			w.WriteHeader(503)
			return
		}
		w.Write([]byte(`{"ok":1}`))
	}))
	defer be.Close()
	rec := httptest.NewRecorder()
	newGW(be.URL).Predict(rec, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{}`)))
	if rec.Code != 200 || n.Load() != 2 {
		t.Fatalf("code %d calls %d", rec.Code, n.Load())
	}
}

func TestTimeoutGivesFallbackAction(t *testing.T) {
	be := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(400 * time.Millisecond)
	}))
	defer be.Close()
	g := newGW(be.URL)
	rec := httptest.NewRecorder()
	g.Predict(rec, httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{}`)))
	if rec.Code != 502 || !strings.Contains(rec.Body.String(), "physics simulator") || g.M.Errors.Load() != 1 {
		t.Fatalf("got %d %s", rec.Code, rec.Body.String())
	}
	m := httptest.NewRecorder()
	g.M.Write(m)
	if !strings.Contains(m.Body.String(), `le="+Inf"} 1`) {
		t.Fatal(m.Body.String())
	}
}

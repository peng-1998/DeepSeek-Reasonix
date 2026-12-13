package boot

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"reasonix/internal/contract/config"
	"reasonix/internal/contract/event"
)

// geminiServer answers the streaming generateContent method with one thought and
// one answer, and records what each request carried.
// https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent
// (read 2026-10-17).
type geminiServer struct {
	mu      sync.Mutex
	bodies  []string
	headers []http.Header
	paths   []string
	queries []string
}

func (g *geminiServer) handler(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	g.mu.Lock()
	g.bodies = append(g.bodies, string(b))
	g.headers = append(g.headers, r.Header.Clone())
	g.paths = append(g.paths, r.URL.Path)
	g.queries = append(g.queries, r.URL.RawQuery)
	n := len(g.bodies)
	g.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	chunks := []string{
		fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":"thinking %d","thought":true,"thoughtSignature":"SIG-%d"}]},"index":0}]}`, n, n),
		fmt.Sprintf(`{"candidates":[{"content":{"role":"model","parts":[{"text":"answer %d"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":15,"cachedContentTokenCount":4,"totalTokenCount":30}}`, n),
	}
	for _, c := range chunks {
		fmt.Fprintf(w, "data: %s\n\n", c)
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}

// A thought the model produced rides the next request exactly as it came, in
// order, beside the answer it belonged to; nothing in the request is a sampling
// parameter, and the request is stateless.
func TestEffectAGeminiThoughtIsReplayedOnTheNextRequest(t *testing.T) {
	isolateConfigHome(t)
	dir := robustTempDir(t)
	t.Chdir(dir)
	g := &geminiServer{}
	srv := httptest.NewServer(http.HandlerFunc(g.handler))
	defer srv.Close()
	writeFile(t, filepath.Dir(config.UserConfigPath()), ".env", "GEMINI_EFFECT_KEY=k-effect\n")
	writeFile(t, filepath.Dir(config.UserConfigPath()), "config.toml", fmt.Sprintf(`default_model = "gem/gemini-3.8-flash"
[agent]
system_prompt = "BASE"
[[providers]]
name = "gem"
kind = "gemini"
base_url = %q
model = "gemini-3.8-flash"
models = ["gemini-3.8-flash"]
api_key_env = "GEMINI_EFFECT_KEY"
`, srv.URL+"/v1beta"))
	ctrl, err := Build(context.Background(), Options{Sink: event.Discard, Model: "gem/gemini-3.8-flash", WorkspaceRoot: dir})
	if err != nil {
		t.Fatal(err)
	}
	defer ctrl.Close()
	for _, prompt := range []string{"first question", "second question"} {
		if err := ctrl.Run(context.Background(), prompt); err != nil {
			t.Fatalf("Run(%q): %v", prompt, err)
		}
	}
	if len(g.bodies) != 2 {
		t.Fatalf("%d requests, want 2", len(g.bodies))
	}
	for i, p := range g.paths {
		if p != "/v1beta/models/gemini-3.8-flash:streamGenerateContent" || g.queries[i] != "alt=sse" || g.headers[i].Get("x-goog-api-key") != "k-effect" {
			t.Fatalf("request %d: path=%q query=%q key=%q headers=%v", i, p, g.queries[i], g.headers[i].Get("x-goog-api-key"), g.headers[i])
		}
	}
	first, second := g.bodies[0], g.bodies[1]
	for _, banned := range []string{"temperature", "top_p"} {
		if strings.Contains(first, banned) {
			t.Fatalf("a sampling parameter reached the wire: %s", first)
		}
	}
	for _, want := range []string{`"systemInstruction":{"parts":[{"text":"BASE`, `"role":"user"`, `"functionDeclarations"`} {
		if !strings.Contains(first, want) {
			t.Fatalf("the first request lacks %s:\n%.600s", want, first)
		}
	}
	replay := `{"role":"model","parts":[{"text":"thinking 1","thought":true,"thoughtSignature":"SIG-1"},{"text":"answer 1"}]}`
	if !strings.Contains(second, replay) || !strings.Contains(second, "second question") {
		t.Fatalf("the first turn did not come back as the parts it was made of:\n%s", second)
	}
}

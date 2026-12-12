package boot

import (
	"context"
	"io/fs"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
	"reasonix/internal/runtime/agent"
)

type bulkReplyProvider struct {
	mu   sync.Mutex
	reqs []provider.Request
}

func (p *bulkReplyProvider) Name() string { return "boot-briefing-test" }

func (p *bulkReplyProvider) Stream(_ context.Context, req provider.Request) (<-chan provider.Chunk, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.mu.Unlock()
	ch := make(chan provider.Chunk, 2)
	ch <- provider.Chunk{Type: provider.ChunkText, Text: strings.Repeat("an assistant answer worth keeping out of context ", 600)}
	ch <- provider.Chunk{Type: provider.ChunkDone}
	close(ch)
	return ch, nil
}

func (p *bulkReplyProvider) lastRequestMessageWith(text string) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.reqs) == 0 {
		return ""
	}
	for _, m := range p.reqs[len(p.reqs)-1].Messages {
		if strings.Contains(m.Content, text) {
			return m.Content
		}
	}
	return ""
}

func (p *bulkReplyProvider) requestCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.reqs)
}

func (p *bulkReplyProvider) lastRequest() provider.Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.reqs) == 0 {
		return provider.Request{}
	}
	return p.reqs[len(p.reqs)-1]
}

func requestCarries(req provider.Request, text string) bool {
	for _, m := range req.Messages {
		if strings.Contains(m.Content, text) {
			return true
		}
	}
	return false
}

// foldArchiveFiles finds the fold-*.md records the retired archive wrote. A fold
// that installs a briefing leaves the transcript as the only record, so a test
// that proves the boundary asserts this list is empty.
func foldArchiveFiles(t *testing.T, roots ...string) []string {
	t.Helper()
	var found []string
	for _, root := range roots {
		if root == "" {
			continue
		}
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			name := d.Name()
			if strings.HasPrefix(name, "fold-") && strings.HasSuffix(name, ".md") {
				found = append(found, path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", root, err)
		}
	}
	return found
}

// TestEffectCompactWritesBriefingNotArchive pins the fold at the boundary a
// user reaches: through the real assembly, /compact makes exactly one tool-free
// summary request, installs the briefing it answered with as what the next
// request carries, and writes no fold-*.md archive.
func TestEffectCompactWritesBriefingNotArchive(t *testing.T) {
	home := isolateConfigHome(t)
	dir := robustTempDir(t)
	t.Chdir(dir)

	rec := &bulkReplyProvider{}
	provider.Register("boot-briefing-test", func(provider.Config) (provider.Provider, error) {
		return rec, nil
	})
	writeFile(t, dir, "reasonix.toml", `
default_model = "test-model"

[agent]
system_prompt = "BASE"

[[providers]]
name = "test-model"
kind = "boot-briefing-test"
model = "x"
`)
	approveWorkspace(t, dir)

	ctrl, err := Build(context.Background(), Options{Sink: event.Discard})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	defer ctrl.Close()
	for i := range 10 {
		if err := ctrl.Run(context.Background(), "continue "+strings.Repeat("x", i+1)); err != nil {
			t.Fatalf("Run %d: %v", i, err)
		}
	}

	before := rec.requestCount()
	verdict, err := ctrl.Compact(context.Background(), agent.CompactRequest{})
	if err != nil {
		t.Fatalf("Compact: %v", err)
	}
	if !verdict.Compacted() {
		t.Fatalf("verdict = %+v, want a fold", verdict)
	}
	if n := rec.requestCount() - before; n != 1 {
		t.Fatalf("a manual compaction made %d model request(s), want exactly one briefing", n)
	}
	fold := rec.lastRequest()
	if !fold.Summary {
		t.Fatal("the fold's one request is not marked as a summary")
	}
	if len(fold.Tools) != 0 {
		t.Fatalf("the briefing request carried %d tool schemas, want none", len(fold.Tools))
	}
	if fold.MaxTokens != 16*1024 {
		t.Fatalf("briefing MaxTokens = %d, want %d", fold.MaxTokens, 16*1024)
	}
	if !requestCarries(fold, "continue x") {
		t.Fatal("the briefing request did not carry the folded work")
	}

	if err := ctrl.Run(context.Background(), "what is left to do"); err != nil {
		t.Fatalf("Run after compact: %v", err)
	}
	briefing := rec.lastRequestMessageWith("<compaction-summary>")
	if briefing == "" {
		t.Fatal("the request after the fold does not carry a briefing")
	}
	if !strings.Contains(briefing, "an assistant answer worth keeping out of context") {
		t.Fatalf("the installed briefing does not carry the summarizer's answer:\n%.400q", briefing)
	}
	if strings.Contains(briefing, "archived, not summarized") {
		t.Fatalf("the request after the fold still carries an archive pointer:\n%.400q", briefing)
	}
	if files := foldArchiveFiles(t, home, dir); len(files) != 0 {
		t.Fatalf("a fold wrote archive files: %v", files)
	}
}

// Through the real assembly: after a fold, asking again by hand folds once more
// once enough new work closed, the report names the fold a summary (not an
// archive), and asking with nothing new is declined in words that do not claim
// a summary is written.
func TestEffectManualCompactAfterAFoldAndItsReporting(t *testing.T) {
	home := isolateConfigHome(t)
	dir := robustTempDir(t)
	t.Chdir(dir)

	rec := &bulkReplyProvider{}
	provider.Register("boot-briefing-again-test", func(provider.Config) (provider.Provider, error) { return rec, nil })
	writeFile(t, dir, "reasonix.toml", `
default_model = "test-model"

[agent]
system_prompt = "BASE"

[[providers]]
name = "test-model"
kind = "boot-briefing-again-test"
model = "x"
`)
	approveWorkspace(t, dir)
	ctrl, err := Build(context.Background(), Options{Sink: event.Discard})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	defer ctrl.Close()
	say := func(n int) {
		t.Helper()
		for i := range n {
			if err := ctrl.Run(context.Background(), "continue "+strings.Repeat("y", i+1)); err != nil {
				t.Fatalf("Run: %v", err)
			}
		}
	}

	say(10)
	if v, err := ctrl.Compact(context.Background(), agent.CompactRequest{}); err != nil || !v.Compacted() {
		t.Fatalf("first fold = %+v, %v", v, err)
	}
	// A fold retains a verbatim tail and the next one waits for enough new
	// closed history, so say more than the tail rather than one turn.
	say(8)
	before := rec.requestCount()
	again, err := ctrl.Compact(context.Background(), agent.CompactRequest{})
	if err != nil {
		t.Fatalf("second Compact: %v", err)
	}
	if !again.Compacted() {
		t.Fatalf("a request by hand after more was said was declined: %+v (%s)", again, agent.CompactDeclineText(again.Reason))
	}
	if n := rec.requestCount() - before; n != 1 {
		t.Fatalf("folding made %d model request(s), want exactly one briefing", n)
	}
	if second := rec.lastRequest(); !second.Summary {
		t.Fatal("the second fold's request is not marked as a summary")
	}
	_, detail := ctrl.ContextReport()
	// A briefing fold is a summary, not an archive. The report derives that from
	// the receipt recording the briefing call's usage (SummaryUsage); a report
	// that still says "archived" means the receipt did not record it.
	if !strings.Contains(detail, "summarized") || strings.Contains(detail, "archived") {
		t.Fatalf("the report does not name the fold a summary:\n%s", detail)
	}
	declined, err := ctrl.Compact(context.Background(), agent.CompactRequest{})
	if err != nil {
		t.Fatalf("third Compact: %v", err)
	}
	if declined.Compacted() {
		t.Fatalf("asking with nothing new folded again: %+v", declined)
	}
	if text := agent.CompactDeclineText(declined.Reason); text == "" || strings.Contains(strings.ToLower(text), "summar") {
		t.Fatalf("decline wording = %q", text)
	}
	if files := foldArchiveFiles(t, home, dir); len(files) != 0 {
		t.Fatalf("a fold wrote archive files: %v", files)
	}
}

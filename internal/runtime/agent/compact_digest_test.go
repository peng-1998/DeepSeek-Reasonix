package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"reasonix/internal/base/testenv"
	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
	"reasonix/internal/contract/tool"
	"reasonix/internal/state/sessionstore"
)

func digestAgent(t *testing.T, sess *sessionstore.Session, sink event.Sink) (*Agent, *countingProvider, string) {
	t.Helper()
	prov := &countingProvider{reply: "## Standing facts\n- a summarizer was asked"}
	dir := testenv.TempDir(t)
	a := New(prov, tool.NewRegistry(), sess, Options{
		ContextWindow: 200_000, CompactRatio: 0.8, SessionPath: filepath.Join(dir, "session.jsonl"),
		WorkspaceID: "ws", ModelRef: "p/m",
		ArchiveDir: testenv.TempDir(t),
	}, sink)
	return a, prov, dir
}

// A fold asks the model for one briefing and installs it: no tools, the user's
// focus in the instruction, and no archive file, because the transcript already
// holds every original message.
func TestAFoldAsksForOneBriefingAndInstallsIt(t *testing.T) {
	sess := foldableSessionOverForce(60)
	for i := range sess.Messages {
		if sess.Messages[i].Role == provider.RoleAssistant {
			sess.Messages[i].Content = "decided: keep the public API stable"
		}
	}
	var done event.Compaction
	a, prov, dir := digestAgent(t, sess, event.FuncSink(func(e event.Event) {
		if e.Kind == event.CompactionDone {
			done = e.Compaction
		}
	}))

	verdict, err := a.CompactNow(context.Background(), CompactRequest{Instructions: "the API contract"})
	if err != nil {
		t.Fatalf("CompactNow: %v", err)
	}
	if !verdict.Compacted() {
		t.Fatalf("verdict = %+v, want a fold", verdict)
	}
	if len(prov.got) != 1 {
		t.Fatalf("the fold made %d provider requests, want exactly one briefing", len(prov.got))
	}
	req := prov.got[0]
	if !req.Summary {
		t.Fatal("the briefing request is not marked as a summary")
	}
	if len(req.Tools) != 0 {
		t.Fatalf("the briefing request carried %d tool schemas, want none", len(req.Tools))
	}
	if system := req.Messages[0].Content; !strings.Contains(system, "the API contract") {
		t.Fatalf("the summarizer never saw the requested focus:\n%.200q", system)
	}
	if !strings.Contains(req.Messages[1].Content, "keep the public API stable") {
		t.Fatal("the briefing request did not carry the folded work")
	}

	visible := a.window().modelVisibleMessages()
	if len(visible) < 2 || !isCompactionSummary(visible[1]) {
		t.Fatalf("visible[1] = %+v, want the installed briefing", visible)
	}
	if !strings.Contains(visible[1].Content, "a summarizer was asked") {
		t.Fatalf("the briefing is not in the context:\n%.200q", visible[1].Content)
	}
	if !strings.Contains(done.Summary, "a summarizer was asked") {
		t.Fatalf("CompactionDone carried %q, want the briefing", done.Summary)
	}
	if files, _ := filepath.Glob(filepath.Join(dir, "session.outputs", "*.md")); len(files) != 0 {
		t.Fatalf("a fold wrote %v; the transcript is the only record", files)
	}
}

// What the host keeps for display only never reaches the model, so it never
// reaches the briefing either.
func TestDisplayOnlyOutputNeverReachesTheBriefing(t *testing.T) {
	sess := foldableSessionOverForce(60)
	local := provider.Message{Role: provider.RoleAssistant, Content: "local-only output that must stay out", LocalOnly: true}
	sess.Messages = append(sess.Messages[:20], append([]provider.Message{local}, sess.Messages[20:]...)...)
	a, prov, _ := digestAgent(t, sess, event.Discard)

	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("CompactNow: %v", err)
	}
	if len(prov.got) == 0 {
		t.Fatal("the fold made no briefing request")
	}
	for _, m := range prov.got[0].Messages {
		if strings.Contains(m.Content, "local-only output that must stay out") {
			t.Fatalf("the briefing request carried display-only output:\n%.200q", m.Content)
		}
	}
}

// A fold keeps the most recent turn verbatim and replaces everything older with
// one briefing: the model resumes from what it was just doing.
func TestAFoldKeepsTheRecentTailAndSummarizesTheRest(t *testing.T) {
	sess := &sessionstore.Session{Messages: []provider.Message{
		{Role: provider.RoleSystem, Content: "sys"},
		{Role: provider.RoleUser, Content: "FIRST-TURN codeword blue-whale"},
		{Role: provider.RoleAssistant, Content: "ok " + strings.Repeat("filler ", 200)},
		{Role: provider.RoleUser, Content: "SECOND-TURN deadline friday"},
		{Role: provider.RoleAssistant, Content: "noted " + strings.Repeat("filler ", 200)},
		{Role: provider.RoleUser, Content: "LAST-TURN owner lin"},
		{Role: provider.RoleAssistant, Content: "done " + strings.Repeat("filler ", 200)},
	}}
	a, _, _ := digestAgent(t, sess, event.Discard)
	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil || !verdict.Compacted() {
		t.Fatalf("CompactNow = %+v, %v; want a fold", verdict, err)
	}
	visible := a.window().modelVisibleMessages()
	if len(visible) < 3 {
		t.Fatalf("visible = %+v, want the system prompt, one briefing and a tail", visible)
	}
	if visible[0].Role != provider.RoleSystem || !isCompactionSummary(visible[1]) {
		t.Fatalf("visible[0:2] = %+v, want the system prompt and one briefing", visible[:2])
	}
	tail := joinContents(visible[2:])
	if !strings.Contains(tail, "LAST-TURN owner lin") {
		t.Fatalf("the tail lost the newest turn: %q", tail)
	}
	if strings.Contains(tail, "SECOND-TURN") || strings.Contains(tail, "blue-whale") {
		t.Fatalf("the tail reaches past the fold: %q", tail)
	}
	if strings.Contains(visible[1].Content, "owner lin") {
		t.Fatalf("the briefing carries the turn that stayed verbatim: %q", visible[1].Content)
	}
}

// A fold publishes addresses, not just words: the index names the canonical
// position of what left the view, and recall reads that same position back. The
// host writes it, so it cannot be summarized away.
func TestAFoldPublishesAddressesRecallCanRead(t *testing.T) {
	sess := &sessionstore.Session{Messages: []provider.Message{
		{Role: provider.RoleSystem, Content: "sys"},
		{Role: provider.RoleUser, Content: "standing constraint: never change the public API"},
		{Role: provider.RoleAssistant, ToolCalls: []provider.ToolCall{{ID: "c1", Name: "bash", Arguments: `{"command":"go test ./..."}`}}},
		{Role: provider.RoleTool, ToolCallID: "c1", Name: "bash", Content: "Error: FAIL ./internal/api"},
	}}
	for range 20 {
		sess.Add(provider.Message{Role: provider.RoleAssistant, Content: strings.Repeat("filler ", 200)})
		sess.Add(provider.Message{Role: provider.RoleUser, Content: "continue"})
	}
	a, _, _ := digestAgent(t, sess, event.Discard)

	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("CompactNow: %v", err)
	}
	summary := latestBriefing(t, a)
	if !strings.Contains(summary, indexSectionHeading) {
		t.Fatalf("the fold published no index:\n%.400q", summary)
	}
	if !strings.Contains(summary, "#1 you") {
		t.Fatalf("the index does not address the user turn at #1:\n%.400q", summary)
	}
	if !strings.Contains(summary, "bash") || !strings.Contains(summary, "go test ./...") {
		t.Fatalf("the index does not name the command it folded:\n%.400q", summary)
	}

	// The address in the index is the address recall reads.
	read, err := a.RecallContext(context.Background(), tool.RecallRequest{Positions: []int{1}})
	if err != nil {
		t.Fatalf("recall #1: %v", err)
	}
	if !strings.Contains(read.Text, "never change the public API") {
		t.Fatalf("recall #1 = %q, want the folded user turn", read.Text)
	}
}

// A session folded by the archive-era build still opens: its projection is a
// valid <compaction-summary> message, so nothing has to be migrated to read it.
// Its body is a pointer, though, and a pointer is not facts — the next fold must
// not carry "read it with read_file" into a briefing, because this build writes
// no such file.
func TestALegacyArchivePointerIsNotCarriedIntoTheNextBriefing(t *testing.T) {
	const legacyPointer = `7 earlier message(s) were moved out of this conversation to free context. They were archived, not summarized: the record is complete and verbatim.

Archive: /tmp/old-session.outputs/fold-abc123.md

Read it with read_file (a window at a time when it is long) or search it with grep for a name, path or keyword. Before you continue, recover from it the goal, the decisions made, the files touched and what remains, and say what you will do next. Do not guess what it contains.`

	sess := &sessionstore.Session{Messages: []provider.Message{
		{Role: provider.RoleSystem, Content: "sys"},
		{Role: provider.RoleUser, Content: "old goal: ship the parser"},
		{Role: provider.RoleAssistant, Content: "working on it"},
		{Role: provider.RoleUser, Content: strings.Repeat("newer work ", 4000)},
		{Role: provider.RoleAssistant, Content: strings.Repeat("newer result ", 4000)},
		{Role: provider.RoleUser, Content: strings.Repeat("latest work ", 2000)},
	}}
	path := filepath.Join(testenv.TempDir(t), "session.jsonl")
	opts := Options{ContextWindow: 200_000, CompactRatio: 0.8, SessionPath: path,
		WorkspaceID: "ws", ModelRef: "p/m", ArchiveDir: testenv.TempDir(t)}
	first := New(&countingProvider{reply: "unused"}, tool.NewRegistry(), sess, opts, event.Discard)
	// The archive-era build wrote exactly this shape: a pointer message and the
	// covered prefix it stood for.
	legacy := sessionstore.CompactionState{
		SchemaVersion: sessionstore.CompactionStateSchemaCurrent,
		Projection: sessionstore.ContextProjection{
			Messages:          []provider.Message{sess.Messages[0], formatSummaryMessage(legacyPointer)},
			CoveredCount:      3,
			CoveredPrefixHash: sessionstore.CoveredPrefixHash(sess.Messages, 3),
			ProjectionVersion: 1,
		},
		PromptCacheKey: first.window().currentPromptCacheKey(),
	}
	if err := sessionstore.SaveCompactionState(path, legacy); err != nil {
		t.Fatalf("SaveCompactionState: %v", err)
	}

	// A fresh process opens the session and must reuse that fold, not replay the
	// transcript it stood for.
	prov := &countingProvider{reply: "## Standing facts\n- a summarizer was asked"}
	a := New(prov, tool.NewRegistry(), sess, opts, event.Discard)
	a.BindSessionPath(path, true)
	if dropped := a.ProjectionDropped(); dropped != ProjectionDropNone {
		t.Fatalf("the saved fold was dropped (%s); an old session must still open on it", dropped)
	}
	visible := a.window().modelVisibleMessages()
	if len(visible) < 2 || !isCompactionSummary(visible[1]) {
		t.Fatalf("visible = %+v, want the saved fold reused", visible)
	}

	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil || !verdict.Compacted() {
		t.Fatalf("CompactNow on a legacy projection = %+v, %v; want a fold", verdict, err)
	}
	if len(prov.got) != 1 {
		t.Fatalf("the fold made %d briefing requests, want 1", len(prov.got))
	}
	sent := prov.got[0].Messages[1].Content
	for _, stale := range []string{"fold-abc123.md", "read_file"} {
		if strings.Contains(sent, stale) {
			t.Fatalf("the new briefing was told to inherit the old pointer (%q):\n%.300q", stale, sent)
		}
	}
	summary := latestBriefing(t, a)
	for _, stale := range []string{"fold-abc123.md", "archived, not summarized"} {
		if strings.Contains(summary, stale) {
			t.Fatalf("the installed briefing still points at the old archive (%q):\n%.300q", stale, summary)
		}
	}
}

// latestBriefing is the <compaction-summary> body the current projection carries.
func latestBriefing(t *testing.T, a *Agent) string {
	t.Helper()
	for _, m := range a.sess.win.compactionState.Projection.Messages {
		if isCompactionSummary(m) {
			return m.Content
		}
	}
	t.Fatal("the projection carries no briefing")
	return ""
}

// The last briefing is carried forward as facts and extended, never summarized
// again: repeating that is what made every fold re-lose what the previous one
// had already lost.
func TestThePriorBriefingIsCarriedForwardNotResummarized(t *testing.T) {
	sess := foldableSessionOverForce(60)
	a, prov, _ := digestAgent(t, sess, event.Discard)

	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("first CompactNow: %v", err)
	}
	if len(prov.got) != 1 {
		t.Fatalf("first fold made %d requests, want 1", len(prov.got))
	}
	firstBriefing := prov.got[0]

	addTurns(sess, 60, 400)
	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("second CompactNow: %v", err)
	}
	if len(prov.got) != 2 {
		t.Fatalf("second fold made %d requests in total, want 2", len(prov.got))
	}
	secondBriefing := prov.got[1]
	carried := secondBriefing.Messages[1].Content
	if !strings.Contains(carried, digestPriorHeading) {
		t.Fatalf("the second briefing was not told to extend the first:\n%.200q", carried)
	}
	// The first briefing's own words ride inside the second request, so a fact
	// it stated does not have to be re-derived from the transcript.
	for _, want := range []string{"word word", "never change the public API"} {
		if !strings.Contains(firstBriefing.Messages[1].Content, want) {
			t.Fatalf("setup: the first request lacked %q", want)
		}
	}
	if !strings.Contains(carried, "a summarizer was asked") {
		t.Fatalf("the prior briefing was dropped instead of carried:\n%.300q", carried)
	}
}

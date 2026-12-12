package agent

import (
	"context"
	"path/filepath"
	"reasonix/internal/state/sessionstore"
	"strings"
	"testing"

	"reasonix/internal/base/testenv"
	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
	"reasonix/internal/contract/tool"
)

// manualAgent sits well below the trigger, which is where a hand-typed compact
// lives: a session that has reached the automatic threshold would have been
// folded without anyone asking.
func manualAgent(t *testing.T, sess *sessionstore.Session) (*Agent, *countingProvider) {
	t.Helper()
	prov := &countingProvider{reply: "## Standing facts\n- never change the public API"}
	a := New(prov, tool.NewRegistry(), sess, Options{
		ContextWindow: 200_000, CompactRatio: 0.8, SessionPath: filepath.Join(testenv.TempDir(t), "session.jsonl"),
		WorkspaceID: "ws", ModelRef: "p/m",
		ArchiveDir: testenv.TempDir(t),
	}, event.Discard)
	return a, prov
}

func addTurns(sess *sessionstore.Session, n, words int) {
	body := strings.Repeat("word ", words)
	for range n {
		sess.Messages = append(sess.Messages,
			provider.Message{Role: provider.RoleAssistant, Content: body},
			provider.Message{Role: provider.RoleUser, Content: "continue"})
	}
}

// Asking is what makes a compaction manual, so the automatic threshold is
// waived — otherwise the command does nothing until the session is already
// large enough that it would have folded on its own.
func TestManualCompactRunsBelowTheAutomaticTrigger(t *testing.T) {
	a, _ := manualAgent(t, foldableSessionOverForce(60))
	if est := a.window().estimatedPromptTokens(a.window().modelVisibleMessages()); est >= a.window().compactTrigger() {
		t.Fatalf("fixture is not below the trigger: %d >= %d", est, a.window().compactTrigger())
	}
	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil {
		t.Fatalf("CompactNow: %v", err)
	}
	if !verdict.Compacted() || foldCalls(a) != 1 {
		t.Fatalf("verdict=%+v folds=%d, want one fold below the trigger", verdict, foldCalls(a))
	}
}

// The complaint this whole cut is about: asking twice over the same context
// bought a second summary of it. Requesting waives the threshold, never this.
func TestManualCompactOnAnUnchangedContextBuysNothing(t *testing.T) {
	a, _ := manualAgent(t, foldableSessionOverForce(60))
	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("first CompactNow: %v", err)
	}
	first := foldCalls(a)

	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil {
		t.Fatalf("second CompactNow: %v", err)
	}
	if foldCalls(a) != first {
		t.Errorf("the second request made %d more folds", foldCalls(a)-first)
	}
	if verdict.Compacted() {
		t.Error("an unchanged context reported a fold")
	}
	// Which gate declines depends on whether the first fold moved the visible
	// input: an unchanged view is caught by the hash, a fresh checkpoint by the
	// new-history rule. The contract is that one of them catches it and says so.
	if verdict.Reason == "" || CompactDeclineText(verdict.Reason) == "" {
		t.Errorf("verdict = %+v, want a reason a frontend can show", verdict)
	}
}

// Asking is the person deciding the fold is worth it: a few new turns after a
// checkpoint do not make /compact answer "too little", only an unchanged
// context does.
func TestManualCompactFoldsAfterALittleNewHistory(t *testing.T) {
	sess := foldableSessionOverForce(60)
	a, _ := manualAgent(t, sess)
	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("first CompactNow: %v", err)
	}
	first := foldCalls(a)

	addTurns(sess, 12, 120)
	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil {
		t.Fatalf("CompactNow after a little more history: %v", err)
	}
	if !verdict.Compacted() || foldCalls(a)-first != 1 {
		t.Errorf("verdict = %+v folds=%d, want one more fold when asked by hand", verdict, foldCalls(a)-first)
	}
}

// Declining is not refusing to work: once enough has been added, asking folds.
func TestManualCompactFoldsOnceEnoughHasBeenAdded(t *testing.T) {
	sess := foldableSessionOverForce(60)
	a, _ := manualAgent(t, sess)
	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("first CompactNow: %v", err)
	}
	first := foldCalls(a)

	// More than the recent tail keeps back: only what closes behind the tail
	// counts as new foldable history, so a session's worth means well over one
	// tail's worth of tokens.
	addTurns(sess, 150, 400)
	verdict, err := a.CompactNow(context.Background(), CompactRequest{})
	if err != nil {
		t.Fatalf("CompactNow after real work: %v", err)
	}
	if !verdict.Compacted() {
		t.Fatalf("verdict = %+v, want a fold once a session's worth of work was added", verdict)
	}
	if got := foldCalls(a) - first; got != 1 {
		t.Errorf("folds for the second fold = %d, want 1", got)
	}
}

// The escape hatch waives economics, not the shape of the result. With nothing
// older than the tail to fold, forcing reports the decline instead of buying a
// digest of a digest; a candidate that is not smaller is refused either way.
func TestForcedCompactOnAnUnchangedContextDeclines(t *testing.T) {
	a, prov := manualAgent(t, foldableSessionOverForce(60))
	if _, err := a.CompactNow(context.Background(), CompactRequest{}); err != nil {
		t.Fatalf("first CompactNow: %v", err)
	}
	first := foldCalls(a)

	verdict, err := a.CompactNow(context.Background(), CompactRequest{IgnoreEconomics: true})
	if err != nil && !IsCompactionDeclined(err) {
		t.Fatalf("forced CompactNow: %v", err)
	}
	if foldCalls(a) != first {
		t.Errorf("a forced request over the retained tail made %d more folds", foldCalls(a)-first)
	}
	if verdict.Compacted() {
		t.Error("a forced request over an unchanged context reported a fold")
	}
	if verdict.Reason == "" || CompactDeclineText(verdict.Reason) == "" {
		t.Errorf("verdict = %+v, want a reason a frontend can show", verdict)
	}
	if len(prov.got) != first {
		t.Errorf("declined requests with %d provider calls; want %d", len(prov.got), first)
	}
}

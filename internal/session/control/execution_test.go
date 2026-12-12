package control

import (
	"path/filepath"
	"strings"
	"testing"

	"reasonix/internal/base/testenv"
	"reasonix/internal/state/execjournal"
)

// TestInterruptedExecutionBlockNamesEveryEntry: a block that says work was cut
// without saying which leaves the model to guess at scope, and a guess about
// half-finished work is worse than the silence it replaced.
func TestInterruptedExecutionBlockNamesEveryEntry(t *testing.T) {
	block := interruptedExecutionBlock([]execjournal.Entry{
		{ID: "call/fleet-1", Name: "research", Grant: "read"},
		{ID: "call/fleet-2", Name: "implement", Grant: "write"},
	})
	for _, want := range []string{"call/fleet-1", "call/fleet-2", "research", "implement", "read", "write"} {
		if !strings.Contains(block, want) {
			t.Errorf("block does not name %q:\n%s", want, block)
		}
	}
	if !strings.HasPrefix(block, "<interrupted-execution>") || !strings.HasSuffix(block, "</interrupted-execution>") {
		t.Errorf("block is not a closed element:\n%s", block)
	}
}

// TestReportedInterruptionsAreRetiredAfterTheTurn: a dead run is reported once.
// A journal nobody settles keeps answering that the run is unfinished, so every
// later request carried the same block and the model kept revisiting a task
// nothing was working on.
func TestReportedInterruptionsAreRetiredAfterTheTurn(t *testing.T) {
	path := filepath.Join(testenv.TempDir(t), "session.jsonl")
	if err := execjournal.Open(path, execjournal.Opening{ID: "call/fleet-1", Name: "research"}); err != nil {
		t.Fatalf("Open: %v", err)
	}
	// Stand where the next process stands: nothing here owns that run.
	execjournal.Disown(path)

	var c Controller
	c.SetSessionPath(path)
	if got := c.InterruptedExecutions(); len(got) != 1 {
		t.Fatalf("interrupted = %+v, want the run the dead process left", got)
	}
	if blocks := c.interruptedExecutionContext(); len(blocks) != 1 {
		t.Fatalf("context blocks = %d, want the one report", len(blocks))
	}

	c.settleReportedInterruptions()

	if got := c.InterruptedExecutions(); len(got) != 0 {
		t.Fatalf("interrupted after the turn = %+v, want none: a run that cannot be resumed is not news twice", got)
	}
	if blocks := c.interruptedExecutionContext(); len(blocks) != 0 {
		t.Fatalf("context blocks after the turn = %d, want none", len(blocks))
	}
}

// TestNoSessionIsNotAnError: a run that persists nothing has no journal to read
// and must report nothing rather than failing. The delegation tools degrade the
// same way, so a headless run stays usable.
func TestNoSessionIsNotAnError(t *testing.T) {
	var c *Controller
	if got := c.InterruptedExecutions(); got != nil {
		t.Fatalf("nil controller returned %+v, want nil", got)
	}
}

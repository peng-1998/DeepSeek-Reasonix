package agent

import (
	"path/filepath"
	"strings"

	"reasonix/internal/state/sessionstore"
	"reasonix/internal/state/store"
)

// outputsDir is where content moved out of context is parked: beside the
// transcript when there is one, the archive the agent inherited otherwise, and
// failing both the scratch directory. read_file reaches all three.
//
// A fold does not write here: the transcript is the only record, and the
// briefing that stands in for it is a message. Tool output too large for a
// result body is what still lands in this directory.
func (a *contextWindow) outputsDir() string {
	if dir := store.SessionOutputsDir(a.sessionPath()); dir != "" {
		return dir
	}
	if root := strings.TrimSpace(a.archiveDir); root != "" {
		return filepath.Join(root, "outputs")
	}
	return sessionstore.ScratchOutputsDir()
}

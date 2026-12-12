package agent

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"reasonix/internal/contract/provider"
	"reasonix/internal/safety/evidence"
)

// A briefing carries what the fold decided mattered; the index says what the
// fold actually took. The difference is retrievability: prose can describe a
// change, only an address lets the model ask for it back, and #n is the address
// recall reads. The host writes it, so it cannot be summarized away or invented.

const (
	// indexSectionHeading carries its own legend: a separate explanatory line
	// would be fixed overhead on every briefing for the rest of the session.
	indexSectionHeading = "## Folded work index (#n = transcript position)"
	// hostFactsHeading marks the facts the host wrote back itself, because the
	// briefing may have missed them and the index keeps them only as context.
	hostFactsHeading = "## Host-retained fold facts"
	// maxHostFacts bounds each list. A fold that touched more than this is
	// better served by the index and by recall than by a longer header.
	maxHostFacts = 20
)

// foldIndexEntry is one folded item reduced to an address and a subject.
type foldIndexEntry struct {
	Pos     int    // canonical transcript position, or -1 when it has none
	Kind    string // "you" for a user turn, else the tool that ran
	Subject string // a path, a command, or the turn's opening words
	Note    string // "failed", "summary only", or empty
	rank    int    // lower survives a trimmed index
}

// Ranks order what survives a bounded index. A user turn comes first because
// its original is words nobody can re-derive; a failed call outranks a read
// because a path already tried is worth more than one merely opened.
const (
	rankDroppedUserTurn = iota
	rankFailedCall
	rankCommand
	rankRead
)

func (e foldIndexEntry) line() string {
	var b strings.Builder
	b.WriteString("- ")
	if e.Pos >= 0 {
		fmt.Fprintf(&b, "#%d ", e.Pos)
	}
	b.WriteString(e.Kind)
	if e.Subject != "" {
		b.WriteString("  " + e.Subject)
	}
	if e.Note != "" {
		b.WriteString("  (" + e.Note + ")")
	}
	return b.String()
}

// buildFoldIndex reduces the folded region to addressable lines. origin maps a
// region position to its canonical index, or -1 for a message an earlier fold
// already took — the prior index lines already address those.
func (a *contextWindow) buildFoldIndex(region []provider.Message, origin func(int) int, kept []bool) []foldIndexEntry {
	var out []foldIndexEntry
	calls := map[string]provider.ToolCall{}
	callAt := map[string]int{}
	for i, m := range region {
		for _, tc := range m.ToolCalls {
			calls[tc.ID] = tc
			callAt[tc.ID] = i
		}
		switch {
		case m.Role == provider.RoleUser && !m.LocalOnly && !isCompactionSummary(m):
			if i < len(kept) && kept[i] {
				continue // held verbatim: the projection already shows it
			}
			out = append(out, foldIndexEntry{
				Pos: origin(i), Kind: "you", Subject: quotedOpening(m.Content),
				Note: "summary only", rank: rankDroppedUserTurn,
			})
		case m.Role == provider.RoleTool:
			call, ok := calls[m.ToolCallID]
			if !ok {
				continue
			}
			failed := isErrorMessage(m)
			rec := evidence.ReceiptFromToolCall(call.Name, json.RawMessage(call.ExecutionArguments()), !failed, a.toolFactsFor(call.Name))
			entry := foldIndexEntry{Pos: origin(callAt[m.ToolCallID]), Kind: call.Name, rank: rankRead}
			switch {
			case rec.Command != "":
				entry.Subject, entry.rank = firstLine(rec.Command), rankCommand
			case len(rec.Paths) > 0:
				entry.Subject = strings.Join(rec.Paths, " ")
			default:
				entry.Subject = summarizeToolArgs(call.Arguments)
			}
			if failed {
				entry.Note, entry.rank = "failed", rankFailedCall
			}
			out = append(out, entry)
		}
	}
	return out
}

// indexBudget is how many tokens the address book may hold: 1% of the window,
// never less than a line. It is small on purpose — the addresses are what the
// model needs, not a second briefing.
func (a *contextWindow) indexBudget() int {
	window := a.effectiveContextWindow()
	if window <= 0 {
		return 1024
	}
	return max(1024, window/100)
}

// renderFoldIndex writes the section: the addresses earlier folds already
// published first, then this fold's by rank, each half of the budget. Anything
// that does not fit is counted, because a silently shorter index would read as
// a shorter history.
func (a *contextWindow) renderFoldIndex(prior []string, fresh []foldIndexEntry, budgetTokens int) []string {
	if budgetTokens <= 0 {
		return nil
	}
	half := budgetTokens / 2
	lines := make([]string, 0, len(prior)+len(fresh))
	spent, dropped := 0, 0
	for _, line := range prior {
		cost := a.textTokens(line)
		if spent+cost > half {
			dropped++
			continue
		}
		spent += cost
		lines = append(lines, line)
	}
	slices.SortStableFunc(fresh, func(x, y foldIndexEntry) int {
		if x.rank != y.rank {
			return x.rank - y.rank
		}
		return x.Pos - y.Pos
	})
	chosen := make([]foldIndexEntry, 0, len(fresh))
	spentFresh := 0
	for _, e := range fresh {
		cost := a.textTokens(e.line())
		if spentFresh+cost > budgetTokens-half {
			dropped++
			continue
		}
		spentFresh += cost
		chosen = append(chosen, e)
	}
	slices.SortStableFunc(chosen, func(x, y foldIndexEntry) int { return x.Pos - y.Pos })
	for _, e := range chosen {
		lines = append(lines, e.line())
	}
	if len(lines) == 0 {
		return nil
	}
	if dropped > 0 {
		lines = append(lines, fmt.Sprintf("- (%d older entries dropped; recall with a query still finds them)", dropped))
	}
	return lines
}

// withFoldAddresses appends what the model could not know: the addresses this
// fold took, and the changes and failures the briefing did not mention. Both are
// host-written, so neither can be summarized away or invented.
func (a *contextWindow) withFoldAddresses(briefing string, priorIndex []string, region []provider.Message, keep []bool, origin func(int) int) string {
	if lines := a.renderFoldIndex(priorIndex, a.buildFoldIndex(region, origin, keep), a.indexBudget()); len(lines) > 0 {
		briefing += "\n\n" + indexSectionHeading + "\n" + strings.Join(lines, "\n")
	}
	if facts := a.hostFoldFacts(region, briefing); len(facts) > 0 {
		briefing += "\n\n" + hostFactsHeading + "\n" + strings.Join(facts, "\n")
	}
	return briefing
}

// splitBriefingSections separates the words a model wrote from the sections the
// host appended, so carrying a briefing forward does not duplicate its index or
// feed those lines back to the summarizer as facts.
func splitBriefingSections(text string) (prose string, index []string) {
	lines := strings.Split(text, "\n")
	proseLines := make([]string, 0, len(lines))
	for i := 0; i < len(lines); i++ {
		line := strings.TrimSpace(lines[i])
		switch line {
		case indexSectionHeading:
			// Everything that follows is host-written address book.
			for j := i + 1; j < len(lines); j++ {
				if entry := strings.TrimSpace(lines[j]); strings.HasPrefix(entry, "- ") {
					index = append(index, entry)
				}
			}
			return strings.TrimSpace(strings.Join(proseLines, "\n")), index
		case hostFactsHeading:
			return strings.TrimSpace(strings.Join(proseLines, "\n")), index
		}
		proseLines = append(proseLines, lines[i])
	}
	return strings.TrimSpace(strings.Join(proseLines, "\n")), index
}

// hostFoldFacts names what the fold changed and what it failed at. It is the
// backstop for the index, not a second copy: only entries the briefing (which by
// then includes the index) does not mention are listed, so the two can only
// differ by what a trimmed index had to drop.
func (a *contextWindow) hostFoldFacts(region []provider.Message, briefing string) []string {
	var changed, failed []string
	calls := map[string]provider.ToolCall{}
	for _, m := range region {
		for _, tc := range m.ToolCalls {
			calls[tc.ID] = tc
		}
		if m.Role != provider.RoleTool {
			continue
		}
		call, ok := calls[m.ToolCallID]
		if !ok {
			continue
		}
		bad := isErrorMessage(m)
		rec := evidence.ReceiptFromToolCall(call.Name, json.RawMessage(call.ExecutionArguments()), !bad, a.toolFactsFor(call.Name))
		switch {
		case bad && rec.Command != "":
			if cmd := firstLine(rec.Command); !strings.Contains(briefing, cmd) {
				failed = appendUnique(failed, cmd)
			}
		case !bad && rec.Mutation:
			for _, p := range rec.Paths {
				if p = strings.TrimSpace(p); p != "" && !strings.Contains(briefing, p) {
					changed = appendUnique(changed, p)
				}
			}
		}
	}
	if len(changed) == 0 && len(failed) == 0 {
		return nil
	}
	var out []string
	for _, p := range changed {
		out = append(out, "- changed: "+clipProgressItem(p))
	}
	for _, c := range failed {
		out = append(out, "- failed: "+clipProgressItem(c))
	}
	return out
}

func appendUnique(list []string, v string) []string {
	if len(list) >= maxHostFacts || slices.Contains(list, v) {
		return list
	}
	return append(list, v)
}

// quotedOpening is a turn's own words up to a line, quoted so a subject can
// never read as an instruction.
func quotedOpening(text string) string {
	line := firstLine(text)
	if line == "" {
		return ""
	}
	return `"` + clipProgressItem(line) + `"`
}


package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
)

// A fold replaces the span it takes with one briefing the model can resume from,
// and the transcript keeps every original message, so a detail the briefing
// missed is still searchable with recall. The briefing is cumulative: the last
// one is carried forward and extended, never re-derived, so a fact survives one
// summary instead of being re-lost at every fold.

const (
	// digestOutputMaxTokens caps one briefing call. The retry allows double it,
	// so a reply cut at the cap is not read as a briefing that carried nothing.
	digestOutputMaxTokens  = 16 * 1024
	digestRetryMaxTokens   = 32 * 1024
	digestTimeout          = 6 * time.Minute
	digestEffort           = "low"
	minDigestFloor         = 1024
	digestNoHeadingRetries = 1
)

// digestSystemPrompt asks for a structured resume briefing under fixed
// headings. The last section is the one that lets the model act without reading
// anything: what is folded is searchable, but knowing which files and commands
// matter saves the search.
const digestSystemPrompt = `You are compacting the earlier part of a coding agent's conversation to save context.
The transcript is archived in full and the agent can search it, but it resumes from your briefing, so write what it needs to continue without searching. The most recent turns stay verbatim beside your briefing, so do not restate them.
Write under these exact headings, omitting a heading only if it has no content:

## Standing facts & constraints
Everything the user stated that still governs the work — names, paths, IDs, versions, preferences, and hard "never do X" rules — in their own words. Be exhaustive; this is the durable contract, so prefer over- to under-including.

## Goal
The user's request and intent.

## Decisions & rationale
Key choices made so far and why — so they are not re-litigated or reversed.

## Files & code
Files read or modified, with the specific facts that matter: signatures, line locations, data shapes, and exact edits applied. Name paths exactly.

## Commands & outcomes
Commands run (builds, tests, git) and their relevant results — what passed, what failed, and the error text that matters.

## Errors & fixes
Problems hit and how they were resolved (or not), so the same dead ends are not repeated.

## Pending & next step
What is still in progress or unstarted, and the single most concrete next action to take.

Rules: be terse — bullet points and fragments, not prose. Preserve identifiers, paths, and numbers exactly. Do NOT invent anything not present in the messages; if something is unknown, leave it out rather than guessing.`

// digestMergeInstruction condenses a briefing that outgrew its budget.
const digestMergeInstruction = `\n\n---\nThis briefing has grown past its budget. Merge it into a shorter briefing under the same headings. Keep every standing fact, path, command and decision; shorten wording, drop repetition and superseded detail, never a fact.`

// digestClosingInstruction ends the summarizer's request.
const digestClosingInstruction = "\n\n---\nThe transcript above is complete. Do not continue the work and do not call tools. Reply now with the briefing, under the required headings."

// digestPriorHeading introduces the carried-forward briefing.
const digestPriorHeading = "An earlier briefing for the work before this transcript is included first. Merge the new work into it: keep every fact it states unless this transcript disproves it, and do not restate it verbatim."

var errDigestNoProvider = errors.New("compaction: no provider to write a summary")

// digestResult is one briefing transaction: the text, what it cost, and how many
// provider requests it took.
type digestResult struct {
	Text     string
	Usage    *provider.Usage
	Attempts int
}

// foldDigested turns a fold into a briefing. The fold's own prior summary is not
// summarized again — it is the carried-forward facts — so repeated compaction
// does not compound summarizer drift.
func (a *contextWindow) foldDigested(ctx context.Context, trigger string, fold []provider.Message, instructions string, sourceTokens int, mustFree bool) (foldSummary, CompactionTelemetry, error) {
	res := foldSummary{Mode: CompactionModeSummarized, Spans: 1, FoldTokens: a.summaryInputTokens(fold)}
	prior, _, fresh := splitPriorDigest(fold)
	dr, err := a.summarizeFold(ctx, fresh, instructions, prior)
	res.Calls, res.RequestAttempts = 1, dr.Attempts
	if dr.Usage != nil {
		res.InputTokens, res.OutputTokens = dr.Usage.PromptTokens, dr.Usage.CompletionTokens
	}
	if err == nil && a.textTokens(dr.Text) > a.digestCap() {
		merged, mergeUsage, mergeAttempts := a.condenseDigest(ctx, dr.Text)
		dr.Text = merged
		res.RequestAttempts += mergeAttempts
		if mergeUsage != nil {
			res.InputTokens += mergeUsage.PromptTokens
			res.OutputTokens += mergeUsage.CompletionTokens
		}
	}
	if err != nil {
		tele := compactionTelemetryFromSummary(trigger, a.cacheState(), sourceTokens, res)
		tele.Error = err.Error()
		if !mustFree {
			return res, tele, err
		}
		// The turn cannot be sent without freeing context, so it resumes from what
		// the host itself knows rather than failing outright. The telemetry says
		// degraded with its cause: this fold freed context, it did not fail.
		res.Mode = CompactionModeDegraded
		res.Text = degradedFoldText(len(fold), err)
		tele.Mode = CompactionModeDegraded
		return res, tele, nil
	}
	res.Text = dr.Text
	return res, compactionTelemetryFromSummary(trigger, a.cacheState(), sourceTokens, res), nil
}

// summarizeFold makes the one bounded, tool-free call that writes the briefing.
func (a *contextWindow) summarizeFold(ctx context.Context, fold []provider.Message, instructions, prior string) (digestResult, error) {
	if a.svc == nil || a.svc.prov == nil {
		return digestResult{}, errDigestNoProvider
	}
	input := a.digestInput(fold, prior)
	system := digestSystemPrompt
	if focus := strings.TrimSpace(instructions); focus != "" {
		system += "\n\nAdditional focus for this compaction (prioritize keeping this):\n" + focus
	}
	return a.askDigest(ctx, system, input, digestOutputMaxTokens, digestClosingInstruction)
}

// condenseDigest merges a briefing that outgrew its budget into a shorter one.
func (a *contextWindow) condenseDigest(ctx context.Context, text string) (string, *provider.Usage, int) {
	merged, err := a.askDigest(ctx, digestSystemPrompt, text, digestOutputMaxTokens, digestMergeInstruction)
	if err != nil {
		// A briefing that is too long is still worth more than losing it.
		return text, merged.Usage, merged.Attempts
	}
	return merged.Text, merged.Usage, merged.Attempts
}

// askDigest runs one summarizer request: no tools, low effort, bounded output,
// and at most one retry when the reply is a tool call in disguise.
func (a *contextWindow) askDigest(ctx context.Context, system, input string, maxTokens int, closing string) (digestResult, error) {
	callCtx, cancel := context.WithTimeout(ctx, digestTimeout)
	defer cancel()

	var out digestResult
	var err error
	for attempt := 0; attempt <= digestNoHeadingRetries; attempt++ {
		var text string
		var usage *provider.Usage
		text, usage, err = a.streamDigest(callCtx, system, input+closing, maxTokens)
		out.Attempts++
		out.Usage = addDigestUsage(out.Usage, usage)
		if err == nil {
			out.Text, err = normalizeDigest(text)
		}
		if err == nil {
			return out, nil
		}
		if callCtx.Err() != nil {
			return out, fmt.Errorf("%w: %w", errSummaryTimeout, callCtx.Err())
		}
	}
	return out, err
}

// addDigestUsage sums the tokens every request in one transaction reported.
func addDigestUsage(sum, next *provider.Usage) *provider.Usage {
	if next == nil {
		return sum
	}
	if sum == nil {
		copied := *next
		return &copied
	}
	sum.PromptTokens += next.PromptTokens
	sum.CompletionTokens += next.CompletionTokens
	sum.TotalTokens += next.TotalTokens
	return sum
}

// normalizeDigest accepts a reply as a briefing. A reply that is a tool call in
// disguise is refused — installing that as a user message would have the next
// turn act on a command nobody ran — but one that simply skipped the headings is
// wrapped under one instead: the words are what the next turn needs, and the
// heading is presentation.
func normalizeDigest(text string) (string, error) {
	t := strings.TrimSpace(text)
	if t == "" {
		return "", errSummaryFailed
	}
	if looksLikeToolCall(t) {
		return "", errSummaryNotDigest
	}
	if hasDigestHeading(t) {
		return t, nil
	}
	return "## Summary\n" + t, nil
}

// looksLikeToolCall reports the one shape a briefing must never be: a request to
// run something.
func looksLikeToolCall(text string) bool {
	lower := strings.ToLower(text)
	if strings.Contains(lower, "<tool_call") || strings.Contains(lower, `"tool_calls"`) {
		return true
	}
	return strings.HasPrefix(strings.TrimSpace(text), "{") && strings.Contains(lower, `"name"`)
}

func (a *contextWindow) streamDigest(ctx context.Context, system, user string, maxTokens int) (string, *provider.Usage, error) {
	a.sess.win.foldCalls.Add(1)
	req := provider.Request{
		Messages: []provider.Message{
			{Role: provider.RoleSystem, Content: system},
			{Role: provider.RoleUser, Content: user},
		},
		MaxTokens:      maxTokens,
		EffortOverride: digestEffort,
		Summary:        true,
	}
	ch, err := a.svc.prov.Stream(ctx, req)
	if err != nil {
		return "", nil, fmt.Errorf("%w: %w", errSummaryFailed, err)
	}
	var out strings.Builder
	var usage *provider.Usage
	for chunk := range ch {
		switch chunk.Type {
		case provider.ChunkText:
			out.WriteString(chunk.Text)
		case provider.ChunkUsage:
			usage = chunk.Usage
		case provider.ChunkError:
			a.emitAuxiliaryUsage(ctx, usage, event.UsageSourceCompaction)
			if chunk.Err != nil {
				return "", usage, fmt.Errorf("%w: %w", errSummaryFailed, chunk.Err)
			}
			return "", usage, errSummaryFailed
		}
	}
	a.emitAuxiliaryUsage(ctx, usage, event.UsageSourceCompaction)
	if strings.TrimSpace(out.String()) == "" {
		return "", usage, errSummaryFailed
	}
	return out.String(), usage, nil
}

// digestInput is the material one call sees: the carried-forward briefing first,
// then the new work.
func (a *contextWindow) digestInput(fold []provider.Message, prior string) string {
	var b strings.Builder
	if prior = strings.TrimSpace(prior); prior != "" {
		b.WriteString(digestPriorHeading)
		b.WriteString("\n\n")
		b.WriteString(prior)
		b.WriteString("\n\n---\nNew work folded since that briefing:\n\n")
	}
	b.WriteString(a.clipForDigest(renderTranscript(fold)))
	return b.String()
}

// clipForDigest bounds the transcript a briefing call reads. The middle goes
// first: the opening states the goal and the end states where the work stands,
// and both are what a briefing is written from.
func (a *contextWindow) clipForDigest(text string) string {
	maxChars := a.digestInputChars()
	if maxChars <= 0 || len(text) <= maxChars {
		return text
	}
	head := maxChars / 2
	tail := maxChars - head
	return text[:head] + fmt.Sprintf("\n\n[... %d characters of this transcript omitted ...]\n\n", len(text)-head-tail) + text[len(text)-tail:]
}

func (a *contextWindow) digestInputChars() int {
	window := a.effectiveContextWindow()
	if window <= 0 {
		return 400_000
	}
	// Leave room for the output and for the prompt itself: a fold that fills the
	// window cannot also be the summarizer's input. Four characters per token is
	// the conservative side of that budget.
	return max(8_000, (window-digestOutputMaxTokens-2_000)*4)
}

// digestCap bounds the accumulated briefing. Past it the briefing is merged into
// something shorter rather than dropped.
func (a *contextWindow) digestCap() int {
	window := a.effectiveContextWindow()
	if window <= 0 {
		return digestMaxTokens
	}
	return max(minDigestFloor, min(digestMaxTokens, window/8))
}

// splitPriorDigest separates the briefing a previous fold installed from the
// messages being folded now. The prior prose becomes the carried-forward facts
// and the prior index lines stay host-side, so neither is summarized again:
// re-summarizing a briefing is what made repeated folds lose facts.
//
// A projection written before briefings existed holds an archive pointer instead.
// Its words are instructions ("read it with read_file") and a path, not facts, so
// they are not carried forward: the transcript still holds the folded span, and a
// new briefing that repeated "read this file" would point at a file this build no
// longer writes.
func splitPriorDigest(fold []provider.Message) (priorProse string, priorIndex []string, fresh []provider.Message) {
	var carried []string
	fresh = make([]provider.Message, 0, len(fold))
	for _, m := range fold {
		if !isCompactionSummary(m) {
			fresh = append(fresh, m)
			continue
		}
		prose, index := splitBriefingSections(stripSummaryTags(m.Content))
		text := strings.TrimSpace(prose)
		if text != "" && !isLegacyArchivePointer(text) {
			carried = append(carried, text)
		}
		priorIndex = append(priorIndex, index...)
	}
	return strings.Join(carried, "\n\n"), priorIndex, fresh
}

// isLegacyArchivePointer reports a compaction summary written by the build that
// archived the folded span to a file. Its body is a pointer, and the phrase it
// opens with is the one stable thing about it.
func isLegacyArchivePointer(text string) bool {
	lower := strings.ToLower(text)
	return strings.Contains(lower, "archived, not summarized") &&
		strings.Contains(lower, "archive:")
}

// stripSummaryTags removes the stable wrapper formatSummaryMessage adds, so the
// briefing carries forward as the words the model wrote.
func stripSummaryTags(content string) string {
	s := strings.TrimSpace(content)
	s = strings.TrimPrefix(s, SummaryTagOpen)
	s = strings.TrimSuffix(s, SummaryTagClose)
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "Summary of earlier conversation (older messages were compacted to save context):")
	return strings.TrimSpace(s)
}

// hasDigestHeading reports whether the reply is a briefing rather than prose or a
// pseudo tool call: one ATX heading line is the whole shape test.
func hasDigestHeading(text string) bool {
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "#") {
			continue
		}
		hashes := len(line) - len(strings.TrimLeft(line, "#"))
		if hashes >= 1 && hashes <= 6 && len(line) > hashes && line[hashes] == ' ' {
			return true
		}
	}
	return false
}

// degradedFoldText is what a fold installs when the summarizer could not run and
// the turn cannot be sent without freeing context.
func degradedFoldText(n int, cause error) string {
	return fmt.Sprintf("%d earlier message(s) were folded to free context, but the automatic summary was unavailable (%s). The transcript still holds every one of them: search it with recall when you need a fact from before this point, and continue from the recent turns above.", n, cause)
}

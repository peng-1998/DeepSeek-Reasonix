package agent

import (
	"reasonix/internal/contract/provider"
)

// foldSummary is what compaction reports about turning a fold into a briefing.
// It is populated even when the call fails, so telemetry still records how large
// the attempt was and what its retries cost.
type foldSummary struct {
	Text       string
	Mode       string
	FoldTokens int
	Spans      int
	// Calls and the token counts are what the briefing cost. They are what the
	// receipt reports, and what tells a summarized fold from one the host had to
	// install without a briefing.
	Calls           int
	RequestAttempts int
	InputTokens     int
	OutputTokens    int
}

// summaryInputTokens sizes messages as summarizer input in the real tokens
// summaryInputBudget is expressed in; estimateTextTokens counts characters and
// would read this fold as four times its cost. The rendered transcript is what
// actually rides in the request, so its per-message framing is measured rather
// than assumed away.
func (a *contextWindow) summaryInputTokens(msgs []provider.Message) int {
	if len(msgs) == 0 {
		return 0
	}
	return a.estimatedPromptTokens([]provider.Message{{
		Role: provider.RoleUser, Content: renderTranscript(msgs),
	}})
}

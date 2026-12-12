package agent

import (
	"context"

	"reasonix/internal/contract/event"
	"reasonix/internal/contract/provider"
)

// emitAuxiliaryUsage bills a call the context window made off the turn's own
// model — a compaction briefing is one — under the source that names it, so its
// spend is visible on its own line instead of hiding inside the turn's total.
func (a *Agent) emitAuxiliaryUsage(ctx context.Context, usage *provider.Usage, source string) {
	observeRootTokenUsage(ctx, usage)
	if a == nil || usage == nil || usage.TotalTokens == 0 || a.svc.sink == nil {
		return
	}
	a.svc.sink.Emit(event.Event{
		Kind:        event.Usage,
		ModelRef:    a.modelRef,
		Usage:       usage,
		Pricing:     a.svc.pricing,
		UsageSource: source,
	})
}

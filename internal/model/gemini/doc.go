// Package gemini speaks Google's generateContent API through its streaming
// method (POST {base}/models/{model}:streamGenerateContent?alt=sse) with a
// hand-written net/http client, stateless: every request carries the whole
// conversation, so the transcript stays Reasonix's own.
//
// A request is a list of turns (contents), each a list of parts: text, an
// attachment as inlineData or fileData, a functionCall, or a functionResponse.
// System messages lift to systemInstruction, tools become functionDeclarations,
// and the effort an entry declares becomes thinkingConfig.thinkingLevel.
//
// Thinking arrives as parts marked thought, carrying a thoughtSignature that must
// be returned unmodified on a later request; the adapter stores the signature on
// the assistant message and puts it back on the first call of the replayed turn.
// The API identifies a tool call by its name and its place in the turn rather
// than by an id, so the adapter issues an id of its own and matches the result
// back by name.
package gemini

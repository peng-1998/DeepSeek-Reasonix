package gemini

import (
	"bytes"
	"encoding/json"
	"log/slog"
)

// Google reads a tool's parameters as its own Schema object, which knows a fixed
// set of keywords and rejects the request on any other. JSON Schema at large is
// wider than that, and a schema carrying, say, additionalProperties is refused
// before the model ever sees the tool — so the adapter narrows every schema here
// instead of letting one tool disable the whole provider.

// schemaKeywords are the keys a Google Schema object understands. Anything else
// is dropped rather than sent: an unknown key fails the request, while a dropped
// constraint only makes the schema more permissive.
var schemaKeywords = map[string]bool{
	"type": true, "format": true, "title": true, "description": true,
	"nullable": true, "default": true, "enum": true, "items": true,
	"properties": true, "required": true, "minItems": true, "maxItems": true,
	"minimum": true, "maximum": true, "anyOf": true, "propertyOrdering": true,
}

// narrowSchema returns the tool parameters Google can read. A schema this build
// cannot narrow is left out rather than sent as something the endpoint rejects;
// the call still runs, with the model told only the tool's name and description.
func narrowSchema(name string, params json.RawMessage) json.RawMessage {
	if len(bytes.TrimSpace(params)) == 0 {
		return json.RawMessage(`{"type":"object","properties":{}}`)
	}
	var schema any
	if err := json.Unmarshal(params, &schema); err != nil {
		return nil
	}
	narrowed, ok := narrowValue(schema).(map[string]any)
	if !ok || len(narrowed) == 0 {
		return nil
	}
	encoded, err := json.Marshal(narrowed)
	if err != nil {
		return nil
	}
	return encoded
}

func narrowValue(value any) any {
	switch typed := value.(type) {
	case map[string]any:
		out := make(map[string]any, len(typed))
		for key, inner := range typed {
			if !schemaKeywords[key] {
				continue
			}
			switch key {
			case "properties":
				// properties is a map of names to schemas, not a schema itself.
				props, ok := inner.(map[string]any)
				if !ok {
					continue
				}
				cleaned := make(map[string]any, len(props))
				for name, prop := range props {
					cleaned[name] = narrowValue(prop)
				}
				out[key] = cleaned
			case "items", "anyOf":
				out[key] = narrowValue(inner)
			case "type":
				// Google takes one type. A union spelled as a list becomes its
				// first real member, and "null" in that list becomes nullable.
				if list, isList := inner.([]any); isList {
					for _, candidate := range list {
						if name, _ := candidate.(string); name != "" && name != "null" {
							out["type"] = name
							break
						}
					}
					if containsString(list, "null") {
						out["nullable"] = true
					}
					continue
				}
				out[key] = inner
			default:
				out[key] = inner
			}
		}
		return out
	case []any:
		out := make([]any, len(typed))
		for i, item := range typed {
			out[i] = narrowValue(item)
		}
		return out
	}
	return value
}

func containsString(list []any, want string) bool {
	for _, item := range list {
		if s, ok := item.(string); ok && s == want {
			return true
		}
	}
	return false
}

// narrowTools writes the declarations, logging the ones that could not be
// narrowed: a tool the model cannot see the arguments of still has to be
// discoverable in the log.
func (c *client) functionDeclaration(name, description string, params json.RawMessage) functionDeclaration {
	decl := functionDeclaration{Name: name, Description: description}
	if narrowed := narrowSchema(name, params); len(narrowed) > 0 {
		decl.Parameters = narrowed
	} else if len(bytes.TrimSpace(params)) > 0 {
		slog.Warn("gemini: tool schema dropped, it is not expressible in the endpoint's Schema",
			"provider", c.name, "tool", name)
	}
	return decl
}

package catalog

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"reasonix/internal/contract/config"
	"reasonix/internal/model/openai"
)

// Google lists models as a different document from the OpenAI shape, at a
// different path and under a different header, so it cannot go through the
// OpenAI listing parser. https://ai.google.dev/api/models (read 2026-10-17):
//
//	GET {base}/models      x-goog-api-key: ...
//	{"models":[{"name":"models/gemini-2.5-pro","supportedGenerationMethods":[
//	  "generateContent","countTokens"],"inputTokenLimit":1048576,...}],
//	 "nextPageToken":"..."}

// geminiMaxPages bounds pagination. A catalog that answers more than ten pages
// is read as ten: the panel is a chooser, not a mirror.
const geminiMaxPages = 10

type geminiModelList struct {
	Models []struct {
		Name                       string   `json:"name"`
		DisplayName                string   `json:"displayName"`
		Description                string   `json:"description"`
		InputTokenLimit            int      `json:"inputTokenLimit"`
		OutputTokenLimit           int      `json:"outputTokenLimit"`
		SupportedGenerationMethods []string `json:"supportedGenerationMethods"`
	} `json:"models"`
	NextPageToken string `json:"nextPageToken"`
}

// fetchGeminiModelListing reads the whole catalog, page by page.
func fetchGeminiModelListing(ctx context.Context, e *config.ProviderEntry, client *http.Client) ([]openai.ListedModel, string, error) {
	if e == nil || strings.TrimSpace(e.BaseURL) == "" {
		return nil, "", fmt.Errorf("fetch models: provider has no base_url")
	}
	key := e.APIKey()
	if e.RequiresAPIKey() && key == "" {
		return nil, "", fmt.Errorf("fetch models: provider %q has no API key (set %s in .env)", e.Name, e.APIKeyEnv)
	}
	var firstURL string
	var listed []openai.ListedModel
	token := ""
	for page := 0; page < geminiMaxPages; page++ {
		target, err := geminiModelsURL(e, token)
		if err != nil {
			return nil, "", err
		}
		if firstURL == "" {
			firstURL = target
		}
		body, err := geminiListingPage(ctx, target, key, e.Headers, client)
		if err != nil {
			if page == 0 {
				return nil, "", err
			}
			// A later page that fails keeps the pages already read: a partial
			// catalog beats an empty panel.
			break
		}
		for _, m := range body.Models {
			if !supportsGenerateContent(m.SupportedGenerationMethods) {
				continue
			}
			if id := strings.TrimPrefix(strings.TrimSpace(m.Name), "models/"); id != "" {
				listed = append(listed, openai.ListedModel{ID: id})
			}
		}
		if token = strings.TrimSpace(body.NextPageToken); token == "" {
			break
		}
	}
	return listed, firstURL, nil
}

// supportsGenerateContent keeps the models a conversation can be held with. An
// entry that declares no methods at all is kept: a relay that omits the field is
// not evidence the model cannot chat.
func supportsGenerateContent(methods []string) bool {
	if len(methods) == 0 {
		return true
	}
	for _, method := range methods {
		if strings.EqualFold(strings.TrimSpace(method), "generateContent") {
			return true
		}
	}
	return false
}

// geminiModelsURL is where a listing is served. The standard base already names
// the version (…/v1beta); a bare host gets the documented version segment, since
// Google does not serve /models unversioned.
func geminiModelsURL(e *config.ProviderEntry, pageToken string) (string, error) {
	base := strings.TrimRight(strings.TrimSpace(e.BaseURL), "/")
	target := strings.TrimSpace(e.ModelsURL)
	if target == "" {
		if base == "" {
			return "", fmt.Errorf("fetch models: base_url is required")
		}
		if strings.HasSuffix(base, "/models") {
			target = base
		} else if geminiVersioned(base) {
			target = base + "/models"
		} else {
			target = base + "/v1beta/models"
		}
	}
	if token := strings.TrimSpace(pageToken); token != "" {
		parsed, err := url.Parse(target)
		if err != nil {
			return "", fmt.Errorf("fetch models: %w", err)
		}
		query := parsed.Query()
		query.Set("pageToken", token)
		parsed.RawQuery = query.Encode()
		target = parsed.String()
	}
	return target, nil
}

// geminiVersioned reports a base that already ends in a version segment. Google
// spells them v1, v1beta, v1alpha — a letter suffix is part of the version, which
// the OpenAI-shaped check (digits only) would miss.
func geminiVersioned(base string) bool {
	segment := base
	if i := strings.LastIndex(base, "/"); i >= 0 {
		segment = base[i+1:]
	}
	if len(segment) < 2 || segment[0] != 'v' {
		return false
	}
	digits := 0
	for _, r := range segment[1:] {
		switch {
		case r >= '0' && r <= '9':
			digits++
		case r >= 'a' && r <= 'z':
			if digits == 0 {
				return false
			}
		default:
			return false
		}
	}
	return digits > 0
}

// geminiListingPage reads one page. A refused status comes back as the same
// error type the OpenAI listing uses, so the probe can tell "this path does not
// exist here" from "this key is wrong" without knowing which vendor answered.
func geminiListingPage(ctx context.Context, target, key string, headers map[string]string, client *http.Client) (geminiModelList, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return geminiModelList{}, err
	}
	req.Header.Set("Accept", "application/json")
	if key != "" {
		req.Header.Set("x-goog-api-key", key)
	}
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		return geminiModelList{}, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return geminiModelList{}, err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return geminiModelList{}, openai.NewModelFetchStatusError(resp.StatusCode, string(body))
	}
	var listing geminiModelList
	if err := json.Unmarshal(body, &listing); err != nil {
		return geminiModelList{}, fmt.Errorf("fetch models: %s did not answer with a Gemini model list: %w", target, err)
	}
	if listing.Models == nil {
		// A readable JSON document with no models array is another vendor's
		// listing shape, not an empty Gemini catalog.
		return geminiModelList{}, openai.NewModelFetchStatusError(http.StatusNotFound, string(body))
	}
	return listing, nil
}

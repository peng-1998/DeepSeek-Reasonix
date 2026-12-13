package catalog

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"reasonix/internal/contract/config"
	"reasonix/internal/model/openai"
)

func geminiEntry(t *testing.T, baseURL string) *config.ProviderEntry {
	t.Helper()
	entry := (&config.ProviderEntry{
		Name: "gem", Kind: "gemini", BaseURL: baseURL, Model: "gemini-2.5-pro", APIKeyEnv: "GEMINI_KEY",
	}).WithAPIKeyForProbe("k-test")
	return &entry
}

// https://ai.google.dev/api/models (read 2026-10-17): models carry their
// supported methods, the name is prefixed with "models/", and the list pages.
func TestAGeminiListingIsPagedFilteredAndStrippedOfItsPrefix(t *testing.T) {
	var pages, auths, paths []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		pages = append(pages, r.URL.Query().Get("pageToken"))
		auths = append(auths, r.Header.Get("x-goog-api-key"))
		paths = append(paths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Query().Get("pageToken") == "" {
			fmt.Fprint(w, `{"models":[
				{"name":"models/gemini-2.5-pro","displayName":"Gemini 2.5 Pro","supportedGenerationMethods":["generateContent","countTokens"]},
				{"name":"models/text-embedding-004","supportedGenerationMethods":["embedContent"]},
				{"name":"models/aqa","supportedGenerationMethods":["generateAnswer"]}],"nextPageToken":"p2"}`)
			return
		}
		fmt.Fprint(w, `{"models":[{"name":"models/gemini-2.5-flash","supportedGenerationMethods":["generateContent"]}]}`)
	}))
	defer srv.Close()

	models, err := FetchModels(context.Background(), geminiEntry(t, srv.URL+"/v1beta"))
	if err != nil {
		t.Fatalf("FetchModels: %v", err)
	}
	if want := []string{"gemini-2.5-pro", "gemini-2.5-flash"}; !slices.Equal(models, want) {
		t.Fatalf("models = %v, want %v: only generateContent models, named without the prefix", models, want)
	}
	if len(pages) != 2 || pages[0] != "" || pages[1] != "p2" {
		t.Fatalf("pages = %v, want the token followed", pages)
	}
	for i, path := range paths {
		if path != "/v1beta/models" || auths[i] != "k-test" {
			t.Fatalf("request %d: path=%q auth=%q", i, path, auths[i])
		}
	}
}

// A bare host gets the documented version segment: Google does not serve
// /models without one.
func TestAGeminiBaseWithoutAVersionGetsOne(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		fmt.Fprint(w, `{"models":[{"name":"models/gemini-2.5-pro","supportedGenerationMethods":["generateContent"]}]}`)
	}))
	defer srv.Close()
	if _, err := FetchModels(context.Background(), geminiEntry(t, srv.URL)); err != nil {
		t.Fatalf("FetchModels: %v", err)
	}
	if gotPath != "/v1beta/models" {
		t.Fatalf("path = %q, want the version segment added", gotPath)
	}
}

// Another vendor's listing is not an empty Gemini catalog: it is a path this
// endpoint does not serve, which is what lets the probe move on.
func TestANonGeminiListingIsAnEndpointMiss(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"data":[{"id":"gpt-4o"}]}`)
	}))
	defer srv.Close()
	_, err := FetchModels(context.Background(), geminiEntry(t, srv.URL+"/v1beta"))
	if err == nil || !openai.IsModelFetchEndpointMiss(err) {
		t.Fatalf("err = %v, want an endpoint miss so the probe tries another shape", err)
	}
}

// The probe must name a Google endpoint for what it is: the listing shape is
// evidence the other shapes cannot produce.
func TestAProbeRecognizesAGeminiEndpoint(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1beta/models" {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		fmt.Fprint(w, `{"models":[{"name":"models/gemini-2.5-pro","supportedGenerationMethods":["generateContent"]},
			{"name":"models/gemini-2.5-flash","supportedGenerationMethods":["generateContent"]}]}`)
	}))
	defer srv.Close()

	got, err := ProbeEndpoint(context.Background(), ProbeOptions{
		BaseURL: srv.URL + "/v1beta", APIKey: "k-test", Client: srv.Client(),
	})
	if err != nil {
		t.Fatalf("ProbeEndpoint: %v", err)
	}
	if got.Kind != "gemini" {
		t.Fatalf("kind = %q, want gemini", got.Kind)
	}
	if !slices.Contains(got.Kinds, "gemini") {
		t.Fatalf("kinds = %v, want gemini among them", got.Kinds)
	}
	// The vendor's order is kept: Google lists the newest models first, and a
	// panel that re-sorts them alphabetically hides that.
	if want := []string{"gemini-2.5-pro", "gemini-2.5-flash"}; !slices.Equal(got.Models, want) {
		t.Fatalf("models = %v, want %v", got.Models, want)
	}
	if got.Default != "gemini-2.5-pro" {
		t.Fatalf("default = %q", got.Default)
	}
}

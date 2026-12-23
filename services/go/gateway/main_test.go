package main

import (
	"net/http"
	"testing"
)

func TestLimitIsPerIPAcrossConnections(t *testing.T) {
	limiter := NewRateLimiter()
	allowed := 0
	for _, addr := range []string{"1.2.3.4:1001", "1.2.3.4:1002", "1.2.3.4:1003", "1.2.3.4:1004", "1.2.3.4:1005", "1.2.3.4:1006"} {
		if limiter.Allow(clientIP(&http.Request{RemoteAddr: addr})) {
			allowed++
		}
	}
	if allowed != 5 {
		t.Fatalf("allowed %d of 6 requests, want 5", allowed)
	}
	if !limiter.Allow(clientIP(&http.Request{RemoteAddr: "5.6.7.8:1001"})) {
		t.Fatal("another IP must have its own limit")
	}
}

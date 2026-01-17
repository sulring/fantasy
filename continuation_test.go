package fantasy

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestContinuationContextPreserved(t *testing.T) {
	t.Parallel()

	ctx := &ContinuationContext{
		IsContinuation:   true,
		ResumeFromStep:   2,
		RetryToolCallIDs: []string{"tool_123"},
		Reason:           "permission_approved",
	}

	call := AgentStreamCall{
		Prompt:       "test",
		Continuation: ctx,
	}

	require.NotNil(t, call.Continuation)
	require.True(t, call.Continuation.IsContinuation)
	require.Equal(t, 2, call.Continuation.ResumeFromStep)
	require.Equal(t, []string{"tool_123"}, call.Continuation.RetryToolCallIDs)
	require.Equal(t, "permission_approved", call.Continuation.Reason)
}

func TestAgentCall_IsContinuation(t *testing.T) {
	t.Parallel()

	t.Run("returns false when nil", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{Prompt: "test"}
		require.False(t, call.IsContinuation())
	})

	t.Run("returns false when IsContinuation is false", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{IsContinuation: false},
		}
		require.False(t, call.IsContinuation())
	})

	t.Run("returns true when set", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{IsContinuation: true},
		}
		require.True(t, call.IsContinuation())
	})
}

func TestAgentCall_ShouldRetryToolCall(t *testing.T) {
	t.Parallel()

	t.Run("returns false when continuation is nil", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{Prompt: "test"}
		require.False(t, call.ShouldRetryToolCall("tool_1"))
	})

	t.Run("returns false when RetryToolCallIDs is empty", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{},
		}
		require.False(t, call.ShouldRetryToolCall("tool_1"))
	})

	t.Run("checks RetryToolCallIDs correctly", func(t *testing.T) {
		t.Parallel()
		call := AgentCall{
			Prompt: "test",
			Continuation: &ContinuationContext{
				RetryToolCallIDs: []string{"tool_1", "tool_2"},
			},
		}
		require.True(t, call.ShouldRetryToolCall("tool_1"))
		require.True(t, call.ShouldRetryToolCall("tool_2"))
		require.False(t, call.ShouldRetryToolCall("tool_3"))
	})
}

func TestAgentStreamCall_IsContinuation(t *testing.T) {
	t.Parallel()

	t.Run("returns false when nil", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{Prompt: "test"}
		require.False(t, call.IsContinuation())
	})

	t.Run("returns false when IsContinuation is false", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{IsContinuation: false},
		}
		require.False(t, call.IsContinuation())
	})

	t.Run("returns true when set", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{IsContinuation: true},
		}
		require.True(t, call.IsContinuation())
	})
}

func TestAgentStreamCall_ShouldRetryToolCall(t *testing.T) {
	t.Parallel()

	t.Run("returns false when continuation is nil", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{Prompt: "test"}
		require.False(t, call.ShouldRetryToolCall("tool_1"))
	})

	t.Run("returns false when RetryToolCallIDs is empty", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{
			Prompt:       "test",
			Continuation: &ContinuationContext{},
		}
		require.False(t, call.ShouldRetryToolCall("tool_1"))
	})

	t.Run("checks RetryToolCallIDs correctly", func(t *testing.T) {
		t.Parallel()
		call := AgentStreamCall{
			Prompt: "test",
			Continuation: &ContinuationContext{
				RetryToolCallIDs: []string{"tool_1", "tool_2"},
			},
		}
		require.True(t, call.ShouldRetryToolCall("tool_1"))
		require.True(t, call.ShouldRetryToolCall("tool_2"))
		require.False(t, call.ShouldRetryToolCall("tool_3"))
	})
}

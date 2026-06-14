package fantasy

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestToolCallPartToContent(t *testing.T) {
	t.Parallel()

	part := ToolCallPart{
		ToolCallID:       "call_123",
		ToolName:         "write",
		Input:            `{"file_path": "test.txt", "content": "hello"}`,
		ProviderExecuted: false,
	}

	content := toolCallPartToContent(part)

	require.Equal(t, "call_123", content.ToolCallID)
	require.Equal(t, "write", content.ToolName)
	require.Equal(t, `{"file_path": "test.txt", "content": "hello"}`, content.Input)
	require.False(t, content.ProviderExecuted)
}

func TestRetryPendingTools(t *testing.T) {
	t.Parallel()

	// Create a mock tool that tracks executions
	executedToolCalls := make([]string, 0)
	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model, WithTools(writeTool)).(*agent)

	// Create message history with a pending tool call using ToolCallPart
	messages := []Message{
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "retry_me",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	// Create continuation context
	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"retry_me"},
		Reason:           "permission_approved",
	}

	// Retry the tool
	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		agentImpl.settings.tools,
		nil,
	)

	require.NoError(t, err)
	require.Len(t, results, 1)
	require.Equal(t, "retry_me", results[0].ToolCallID)
	require.Equal(t, "write", results[0].ToolName)
	require.Len(t, executedToolCalls, 1)
	require.Equal(t, "retry_me", executedToolCalls[0])
}

func TestRetryPendingTools_NilContinuation(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model).(*agent)

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		nil,
		[]Message{},
		nil,
		nil,
	)

	require.NoError(t, err)
	require.Nil(t, results)
}

func TestRetryPendingTools_EmptyRetryIDs(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model).(*agent)

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{},
	}

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		[]Message{},
		nil,
		nil,
	)

	require.NoError(t, err)
	require.Nil(t, results)
}

func TestRetryPendingTools_NonExistentToolCall(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model).(*agent)

	messages := []Message{
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				TextPart{Text: "Hello"},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"nonexistent_id"},
	}

	_, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		nil,
		nil,
	)

	require.Error(t, err)
	require.Contains(t, err.Error(), "no tool calls found matching retry IDs")
	require.Contains(t, err.Error(), "nonexistent_id")
}

func TestRetryPendingTools_MultipleToolCalls(t *testing.T) {
	t.Parallel()

	// Track execution order
	executionOrder := make([]string, 0)

	readTool := &mockTool{
		name:        "read",
		description: "Read a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file contents", IsError: false}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model, WithTools(readTool, writeTool)).(*agent)

	// Create message history with multiple pending tool calls
	messages := []Message{
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_1",
					ToolName:   "read",
					Input:      `{"path": "file1.txt"}`,
				},
				ToolCallPart{
					ToolCallID: "tool_2",
					ToolName:   "write",
					Input:      `{"file_path": "file2.txt", "content": "data"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_1", "tool_2"},
	}

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		agentImpl.settings.tools,
		nil,
	)

	require.NoError(t, err)
	require.Len(t, results, 2)
	require.Equal(t, "tool_1", results[0].ToolCallID)
	require.Equal(t, "tool_2", results[1].ToolCallID)
	require.Equal(t, []string{"tool_1", "tool_2"}, executionOrder)
}

func TestRetryPendingTools_PartialRetry(t *testing.T) {
	t.Parallel()

	// Only retry one of two tool calls
	executedToolCalls := make([]string, 0)

	readTool := &mockTool{
		name:        "read",
		description: "Read a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file contents", IsError: false}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model, WithTools(readTool, writeTool)).(*agent)

	messages := []Message{
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_1",
					ToolName:   "read",
					Input:      `{"path": "file1.txt"}`,
				},
				ToolCallPart{
					ToolCallID: "tool_2",
					ToolName:   "write",
					Input:      `{"file_path": "file2.txt", "content": "data"}`,
				},
			},
		},
	}

	// Only retry tool_2
	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_2"},
	}

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		agentImpl.settings.tools,
		nil,
	)

	require.NoError(t, err)
	require.Len(t, results, 1)
	require.Equal(t, "tool_2", results[0].ToolCallID)
	require.Len(t, executedToolCalls, 1)
	require.Equal(t, "tool_2", executedToolCalls[0])
}

func TestRetryPendingTools_WithCallback(t *testing.T) {
	t.Parallel()

	callbackResults := make([]ToolResultContent, 0)

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model, WithTools(writeTool)).(*agent)

	messages := []Message{
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "retry_me",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"retry_me"},
	}

	callback := func(result ToolResultContent) error {
		callbackResults = append(callbackResults, result)
		return nil
	}

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		agentImpl.settings.tools,
		callback,
	)

	require.NoError(t, err)
	require.Len(t, results, 1)
	require.Len(t, callbackResults, 1)
	require.Equal(t, "retry_me", callbackResults[0].ToolCallID)
}

func TestRetryPendingTools_ToolCallsAcrossMultipleMessages(t *testing.T) {
	t.Parallel()

	executedToolCalls := make([]string, 0)

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model, WithTools(writeTool)).(*agent)

	// Tool calls spread across multiple assistant messages
	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "Do something"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_1",
					ToolName:   "write",
					Input:      `{"file_path": "file1.txt", "content": "hello"}`,
				},
			},
		},
		{
			Role: MessageRoleTool,
			Content: []MessagePart{
				ToolResultPart{
					ToolCallID: "tool_1",
					Output:     ToolResultOutputContentText{Text: "done"},
				},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_2",
					ToolName:   "write",
					Input:      `{"file_path": "file2.txt", "content": "world"}`,
				},
			},
		},
	}

	// Retry tool_2 from the second assistant message
	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_2"},
	}

	results, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		agentImpl.settings.tools,
		nil,
	)

	require.NoError(t, err)
	require.Len(t, results, 1)
	require.Equal(t, "tool_2", results[0].ToolCallID)
	require.Len(t, executedToolCalls, 1)
}

func TestRetryPendingTools_IgnoresUserAndToolMessages(t *testing.T) {
	t.Parallel()

	model := &mockLanguageModel{}
	agentImpl := NewAgent(model).(*agent)

	// Messages that don't contain assistant tool calls
	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "User message"},
			},
		},
		{
			Role: MessageRoleTool,
			Content: []MessagePart{
				ToolResultPart{
					ToolCallID: "tool_1",
					Output:     ToolResultOutputContentText{Text: "result"},
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_1"},
	}

	_, err := agentImpl.retryPendingTools(
		context.Background(),
		continuation,
		messages,
		nil,
		nil,
	)

	require.Error(t, err)
	require.Contains(t, err.Error(), "no tool calls found matching retry IDs")
}

// === Stream Continuation Tests ===

func TestStreamWithContinuation(t *testing.T) {
	t.Parallel()

	executedToolCalls := make([]string, 0)

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "text-1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "text-1", Delta: "Done"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "text-1"}) {
					return
				}
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(writeTool))

	// Simulate a conversation that stopped at tool call
	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "write hello to file"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "write_123",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	// Create continuation
	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"write_123"},
		Reason:           "permission_approved",
	}

	// Track callbacks
	var toolResultsReceived []ToolResultContent

	// Stream with continuation
	result, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt:       "", // Empty for continuation
		Messages:     messages,
		Continuation: continuation,
		OnToolResult: func(result ToolResultContent) error {
			toolResultsReceived = append(toolResultsReceived, result)
			return nil
		},
	})

	require.NoError(t, err)
	require.NotNil(t, result)

	// Verify tool was retried
	require.Len(t, toolResultsReceived, 1)
	require.Equal(t, "write_123", toolResultsReceived[0].ToolCallID)
	require.Len(t, executedToolCalls, 1)
	require.Equal(t, "write_123", executedToolCalls[0])
}

func TestStreamContinuationWithMultipleTools(t *testing.T) {
	t.Parallel()

	executionOrder := make([]string, 0)

	readTool := &mockTool{
		name:        "read",
		description: "Read a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file contents", IsError: false}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "text-1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "text-1", Delta: "Completed"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "text-1"}) {
					return
				}
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(readTool, writeTool))

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "read and write files"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "read_1",
					ToolName:   "read",
					Input:      `{"path": "input.txt"}`,
				},
				ToolCallPart{
					ToolCallID: "write_2",
					ToolName:   "write",
					Input:      `{"file_path": "output.txt", "content": "data"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"read_1", "write_2"},
		Reason:           "permission_approved",
	}

	var toolResultsReceived []ToolResultContent

	result, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt:       "",
		Messages:     messages,
		Continuation: continuation,
		OnToolResult: func(result ToolResultContent) error {
			toolResultsReceived = append(toolResultsReceived, result)
			return nil
		},
	})

	require.NoError(t, err)
	require.NotNil(t, result)
	require.Len(t, toolResultsReceived, 2)
	require.Equal(t, []string{"read_1", "write_2"}, executionOrder)
}

func TestStreamContinuationWithRetryFailure(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "do something"},
			},
		},
		// No tool calls in history
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"nonexistent_tool"},
		Reason:           "permission_approved",
	}

	_, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt:       "",
		Messages:     messages,
		Continuation: continuation,
	})

	// Should return error about tool call not found
	require.Error(t, err)
	require.Contains(t, err.Error(), "nonexistent_tool")
}

func TestStreamNoContinuation(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "text-1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "text-1", Delta: "Hello"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "text-1"}) {
					return
				}
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	result, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt: "Hello, world!",
		// No Continuation field set
	})

	require.NoError(t, err)
	require.NotNil(t, result)
}

func TestStreamContinuationWithEmptyRetryIDs(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "text-1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "text-1", Delta: "Continued"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "text-1"}) {
					return
				}
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "hello"},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{}, // Empty - nothing to retry
		Reason:           "resumed",
	}

	// Need a prompt since no tool retry will happen
	result, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt:       "continue",
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)
	require.NotNil(t, result)
}

func TestStreamContinuationEmptyPromptBuildsFromMessages(t *testing.T) {
	t.Parallel()

	var receivedPrompt Prompt

	mockModel := &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			receivedPrompt = call.Prompt
			return func(yield func(StreamPart) bool) {
				if !yield(StreamPart{Type: StreamPartTypeTextStart, ID: "text-1"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextDelta, ID: "text-1", Delta: "Done"}) {
					return
				}
				if !yield(StreamPart{Type: StreamPartTypeTextEnd, ID: "text-1"}) {
					return
				}
				yield(StreamPart{
					Type:         StreamPartTypeFinish,
					Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
					FinishReason: FinishReasonStop,
				})
			}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(writeTool), WithSystemPrompt("You are a helpful assistant."))

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "write hello"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_1",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_1"},
		Reason:           "permission_approved",
	}

	_, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt:       "", // Empty prompt for continuation
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)

	// Verify prompt was built from messages (system + messages + tool result)
	// System message + user message + assistant message (original) + tool result message
	require.True(t, len(receivedPrompt) >= 3, "Expected at least 3 messages in prompt")

	// First should be system message
	require.Equal(t, MessageRoleSystem, receivedPrompt[0].Role)
}

// === Generate Continuation Tests ===

func TestGenerateWithContinuation(t *testing.T) {
	t.Parallel()

	executedToolCalls := make([]string, 0)

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executedToolCalls = append(executedToolCalls, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			return &Response{
				Content: []Content{
					TextContent{Text: "Done"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(writeTool))

	// Simulate a conversation that stopped at tool call
	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "write hello to file"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "write_123",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	// Create continuation
	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"write_123"},
		Reason:           "permission_approved",
	}

	// Generate with continuation
	result, err := agent.Generate(context.Background(), AgentCall{
		Prompt:       "", // Empty for continuation
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)
	require.NotNil(t, result)

	// Verify tool was retried
	require.Len(t, executedToolCalls, 1)
	require.Equal(t, "write_123", executedToolCalls[0])
}

func TestGenerateNoContinuation(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			return &Response{
				Content: []Content{
					TextContent{Text: "Hello!"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	result, err := agent.Generate(context.Background(), AgentCall{
		Prompt: "Hello, world!",
		// No Continuation field set
	})

	require.NoError(t, err)
	require.NotNil(t, result)
}

func TestGenerateContinuationWithRetryFailure(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			return &Response{
				Content: []Content{
					TextContent{Text: "Done"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "do something"},
			},
		},
		// No tool calls in history
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"nonexistent_tool"},
		Reason:           "permission_approved",
	}

	_, err := agent.Generate(context.Background(), AgentCall{
		Prompt:       "",
		Messages:     messages,
		Continuation: continuation,
	})

	// Should return error about tool call not found
	require.Error(t, err)
	require.Contains(t, err.Error(), "nonexistent_tool")
}

func TestGenerateContinuationWithEmptyRetryIDs(t *testing.T) {
	t.Parallel()

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			return &Response{
				Content: []Content{
					TextContent{Text: "Continued"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	agent := NewAgent(mockModel)

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "hello"},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{}, // Empty - nothing to retry
		Reason:           "resumed",
	}

	// Need a prompt since no tool retry will happen
	result, err := agent.Generate(context.Background(), AgentCall{
		Prompt:       "continue",
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)
	require.NotNil(t, result)
}

func TestGenerateContinuationWithMultipleTools(t *testing.T) {
	t.Parallel()

	executionOrder := make([]string, 0)

	readTool := &mockTool{
		name:        "read",
		description: "Read a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path": map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file contents", IsError: false}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			executionOrder = append(executionOrder, call.ID)
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			return &Response{
				Content: []Content{
					TextContent{Text: "Completed"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(readTool, writeTool))

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "read and write files"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "read_1",
					ToolName:   "read",
					Input:      `{"path": "input.txt"}`,
				},
				ToolCallPart{
					ToolCallID: "write_2",
					ToolName:   "write",
					Input:      `{"file_path": "output.txt", "content": "data"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"read_1", "write_2"},
		Reason:           "permission_approved",
	}

	result, err := agent.Generate(context.Background(), AgentCall{
		Prompt:       "",
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)
	require.NotNil(t, result)
	require.Equal(t, []string{"read_1", "write_2"}, executionOrder)
}

func TestGenerateContinuationEmptyPromptBuildsFromMessages(t *testing.T) {
	t.Parallel()

	var receivedPrompt Prompt

	mockModel := &mockLanguageModel{
		generateFunc: func(ctx context.Context, call Call) (*Response, error) {
			receivedPrompt = call.Prompt
			return &Response{
				Content: []Content{
					TextContent{Text: "Done"},
				},
				FinishReason: FinishReasonStop,
				Usage:        Usage{InputTokens: 5, OutputTokens: 2, TotalTokens: 7},
			}, nil
		},
	}

	writeTool := &mockTool{
		name:        "write",
		description: "Write to a file",
		parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_path": map[string]any{"type": "string"},
				"content":   map[string]any{"type": "string"},
			},
		},
		executeFunc: func(ctx context.Context, call ToolCall) (ToolResponse, error) {
			return ToolResponse{Content: "file written", IsError: false}, nil
		},
	}

	agent := NewAgent(mockModel, WithTools(writeTool), WithSystemPrompt("You are a helpful assistant."))

	messages := []Message{
		{
			Role: MessageRoleUser,
			Content: []MessagePart{
				TextPart{Text: "write hello"},
			},
		},
		{
			Role: MessageRoleAssistant,
			Content: []MessagePart{
				ToolCallPart{
					ToolCallID: "tool_1",
					ToolName:   "write",
					Input:      `{"file_path": "test.txt", "content": "hello"}`,
				},
			},
		},
	}

	continuation := &ContinuationContext{
		IsContinuation:   true,
		RetryToolCallIDs: []string{"tool_1"},
		Reason:           "permission_approved",
	}

	_, err := agent.Generate(context.Background(), AgentCall{
		Prompt:       "", // Empty prompt for continuation
		Messages:     messages,
		Continuation: continuation,
	})

	require.NoError(t, err)

	// Verify prompt was built from messages (system + messages + tool result)
	// System message + user message + assistant message (original) + tool result message
	require.True(t, len(receivedPrompt) >= 3, "Expected at least 3 messages in prompt")

	// First should be system message
	require.Equal(t, MessageRoleSystem, receivedPrompt[0].Role)
}

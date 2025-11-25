# Separating Reasoning from Answers with LM Studio

## The Problem

The `gpt-oss-20b` model is a **thinking model** (like OpenAI's o1/o3) that outputs its internal reasoning process before generating the final answer:

```
[HyDE] Hypothetical Document: Need to answer: Operalia helped launch career...?
Which soprano? Likely "Anna Netrebko" Russian. But Operalia launched many.
Maybe "Katherine Jenkins"? She is W...
```

This reasoning text is **not** what we want for HyDE - we need clean, Wikipedia-style paragraphs.

## The Solution: Automatic Reasoning Separation

LM Studio (v0.3.9+) **automatically separates** reasoning tokens into a `reasoning_content` field even when using the standard Chat Completions API (`/v1/chat/completions`). This means:

1. **Reasoning goes into** `reasoning_content` field (not returned in content)
2. **Only the final answer** appears in `response.content`
3. **No special configuration needed** - works automatically
4. **Works at the API level** - no prompting tricks needed

## Implementation

### Changes Made to `hyde_workflow.py`

#### 1. Switched from `OpenAI` to `ChatOpenAI`

**Before (Legacy Completions API):**
```python
from langchain_openai import OpenAI

self.llm = OpenAI(
    model_name=llm_model_name,
    openai_api_base=api_base,
    openai_api_key="lm-studio",
    temperature=0.3,
    max_tokens=150
)
```

**After (Chat Completions API):**
```python
from langchain_openai import ChatOpenAI

self.llm = ChatOpenAI(
    model=llm_model_name,
    base_url=api_base,
    api_key="lm-studio",
    temperature=0.3,
    max_tokens=150
)
```

**Why this works:**
- LM Studio 0.3.9+ automatically puts reasoning in `reasoning_content` field
- The main `content` field contains only the clean answer
- No special parameters needed - it's automatic!

#### 2. Updated Method Calls to Use Chat Format

**Before:**
```python
prompt = "Answer this question..."
hypothetical_doc = self.llm.invoke(prompt)
```

**After:**
```python
messages = [
    {
        "role": "user",
        "content": "Answer this question..."
    }
]
response = self.llm.invoke(messages)
hypothetical_doc = response.content  # Clean answer only, no reasoning
```

## How It Works

### LM Studio's Automatic Reasoning Separation

When you use the standard Chat Completions API (`/v1/chat/completions`) with a thinking model on LM Studio 0.3.9+:

1. **Model generates reasoning** internally
2. **Model generates final answer** based on reasoning
3. **LM Studio separates them automatically**:
   - Reasoning → `reasoning_content` field (not included in response)
   - Answer → `content` field (what you receive)
4. **You only see the clean answer** in `response.content`

### Why This is Better Than the Responses API

Initially, we tried using the Responses API (`/v1/responses`), but ran into compatibility issues with LangChain:

- Responses API expects: `{"input": "string", "reasoning": {...}}`
- ChatOpenAI sends: `{"messages": [...]}`
- Result: **Error 400: Invalid type for 'input'**

The solution: Use the standard Chat Completions API, which LM Studio already handles correctly by automatically separating reasoning.

## Requirements

### LM Studio Version
- **Minimum:** LM Studio v0.3.9 (for automatic `reasoning_content` field separation)
- **Recommended:** LM Studio v0.3.29+ (for best performance and bug fixes)

### LangChain Version
- Any version that includes `ChatOpenAI` from `langchain_openai`
- No special version requirements - we use standard Chat Completions API

The key is having LM Studio 0.3.9+, which automatically handles the reasoning separation for you.

## Testing the Changes

### Quick Test

Run a single HyDE query to verify the output is clean:

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 5 \
  --vector-store-name chroma_full_7405q \
  --hyde-only
```

**What to look for:**
- ✅ **No reasoning traces** in `[HyDE] Hypothetical Document:` output
- ✅ **Clean Wikipedia-style paragraphs**
- ✅ **No "Need to answer:" or "Likely" or "Maybe"**
- ✅ **No `<|channel|>` or other special tokens**

**Example Good Output:**
```
[HyDE] Hypothetical Document: The capital of France is Paris, which is located in the
north-central part of the country. Paris has been the capital since the 12th century
and is the country's largest city.
```

**Example Bad Output (old behavior):**
```
[HyDE] Hypothetical Document: Need to answer: What is the capital of France?
Likely "Paris" since it's the most well-known French city. Maybe Lyon? No, definitely Paris...
```

### Full Comparison Test

Compare with your previous results:

```bash
python run_comparison.py \
  --hotpotqa dev_500_recomp.json \
  --max-questions 25 \
  --vector-store-name chroma_full_7405q \
  --output-dir ./results/hyde_with_responses_api \
  --hyde-only
```

**Expected improvements:**
- Higher BLEU-4 scores (target: > 0.02, was 0.0046)
- Higher ROUGE-L scores (target: > 0.15, was 0.0435)
- Cleaner hypothetical documents
- No more context length errors

## Troubleshooting

### Issue 1: Error 400 - Invalid type for 'input'

**Problem:** This means the code is trying to use the Responses API format

**Solution:** Make sure `output_version` parameter is **NOT** set in ChatOpenAI initialization. Remove it if present.

### Issue 2: Still seeing reasoning in output

**Possible causes:**
1. LM Studio version too old (< 0.3.9)
2. Model doesn't support reasoning separation (not all models do)

**Debug steps:**
```python
# Add debug print to see what's in the response
response = self.llm.invoke(messages)
print(f"Response content: {response.content}")
print(f"Response metadata: {response.response_metadata}")

# Check if reasoning_content field exists
if hasattr(response, 'response_metadata'):
    metadata = response.response_metadata
    if 'reasoning_content' in metadata:
        print(f"Reasoning was separated successfully!")
        print(f"Reasoning: {metadata['reasoning_content']}")
```

**Solution:**
- Update LM Studio to v0.3.9+ from https://lmstudio.ai
- Check that `gpt-oss-20b` model is loaded correctly

### Issue 4: Performance Still Poor

If HyDE still underperforms Regular RAG after these changes:

**This is expected** because:
1. **Model size**: 20B parameters vs GPT-3's 175B
2. **Dataset**: HotpotQA is Wikipedia-based (small vocabulary gap)
3. **Task**: Multi-hop reasoning favors other methods

**Next steps:**
- Focus on CRAG (your best performer: BLEU-4: 0.0609)
- Try other retrieval methods (Self-RAG, IRCoT)
- Consider using HyDE only for domain-specific corpora

## API Endpoint Details

### What We Use: Standard Chat Completions API
```
http://127.0.0.1:1234/v1/chat/completions
```

**On LM Studio 0.3.9+:**
- Automatically separates reasoning into `reasoning_content` field
- Returns only clean answer in `content` field
- Works with all LangChain chat models
- No special configuration needed

**On older LM Studio versions:**
- Returns reasoning mixed with answer in `content` field
- No automatic separation

### Alternative: Responses API (Not Used)
```
http://127.0.0.1:1234/v1/responses
```

We initially tried this API, but it has compatibility issues with LangChain:
- Requires `{"input": "string"}` format (not `{"messages": [...]}`)
- LangChain's ChatOpenAI doesn't format requests correctly for this endpoint
- Results in "Error 400: Invalid type for 'input'"

**Bottom line:** Stick with the standard Chat Completions API - it works automatically!

## References

- [LM Studio Responses API Docs](https://lmstudio.ai/docs/developer/openai-compat/responses)
- [LM Studio v0.3.29 Blog Post](https://lmstudio.ai/blog/lmstudio-v0.3.29)
- [OpenAI Reasoning Models Guide](https://platform.openai.com/docs/guides/reasoning)
- [LangChain GitHub Issue #31326](https://github.com/langchain-ai/langchain/issues/31326)
- [Fixing LM Studio Reasoning Content](https://www.ernestchiang.com/en/posts/2025/lm-studio-separate-reasoning-content-in-api-responses/)
- [Better Performance with Responses API](https://cookbook.openai.com/examples/responses_api/reasoning_items)

## Summary

**LM Studio's automatic reasoning separation** is the proper, non-hacky solution to separating reasoning from answers when using thinking models. Instead of:

❌ Prompting tricks ("Don't show your thinking")
❌ Regex parsing to remove reasoning traces
❌ Stop sequences and pattern matching

We use:

✅ **Automatic API-level separation** via LM Studio 0.3.9+
✅ **Standard Chat Completions API** (no special endpoints needed)
✅ **Native LangChain ChatOpenAI** (no custom parameters)
✅ **Automatic handling** of reasoning vs answer tokens

This is how applications and developers properly handle thinking models - the API provider (LM Studio) automatically separates reasoning from the response content.

---
title: MUSE
emoji: 🎵
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# MUSE (MCP-Unified Sentiment Engine)

A clean, modular implementation of Twitter sentiment analysis with training, inference, and a Gradio web interface with **MCP (Model Context Protocol) support**.

![demo](demo.png)

## Connecting to MCP Server

**For Claude Desktop** (add to `claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "twitter-sentiment": {
      "command": "python",
      "args": ["app.py"],
      "cwd": "/path/to/twitter_sentiment_analysis"
    }
  }
}
```

**For Cursor/VS Code** (add to `.cursor/mcp.json` or settings):
```json
{
  "mcpServers": {
    "twitter-sentiment": {
      "command": "python",
      "args": ["app.py"],
      "cwd": "/path/to/twitter_sentiment_analysis"
    }
  }
}
```

## Configuration

All settings are in `config.yaml`:

- **Data paths and preprocessing options**
- **TF-IDF vectorizer parameters**
- **Model hyperparameters**
- **Training settings (CV folds, scoring, etc.)**
- **Gradio UI settings** (including MCP server port)

## Preprocessing Pipeline

The text preprocessing includes:
1. Expand contractions (don't → do not)
2. Lowercase
3. Remove URLs
4. Remove HTML tags
5. Remove punctuation
6. Remove digits
7. Convert emojis to text (:smile:)
8. Tokenize
9. Remove stopwords
10. Lemmatize with POS tagging
11. Filter short tokens (< 3 chars)



## Models

| Model | Description |
|-------|-------------|
| Logistic Regression | Multinomial LR with L2 regularization |
| Naive Bayes | Multinomial NB with TF-IDF features |
| Ensemble | Soft voting of top 3 LR + top 3 NB models |


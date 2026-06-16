# Dataset Plan for MutualFund-LLM

## Dataset Goals

The goal of the MutualFund-LLM dataset is to assemble a high-quality, domain-specific corpus for building a mutual fund language model from scratch. The dataset should cover:

- Mutual fund fundamentals and concepts
- Investment strategies and risk management
- Regulatory guidance and investor protection
- Product-specific documentation such as SIP, NAV, KYC, ELSS, and expense ratios
- FAQs and educational materials for retail investors

The dataset must be free from pretrained LLM sources, third-party language models, and external vector databases. All content should be collected, cleaned, and prepared locally.

## Data Sources

### AMFI

AMFI is the primary source for official mutual fund educational content in India. The dataset will include pages from the AMFI knowledge center such as:

- Introduction to mutual funds
- Benefits of mutual funds
- Risk factors in mutual funds
- Types of mutual funds
- SIP, NAV, KYC, ELSS, expense ratios

### SEBI

SEBI provides regulatory guidance and investor protection information relevant to mutual funds. Key SEBI content includes:

- Mutual fund regulations
- Investor education materials
- Circulars and regulatory announcements

### FAQs

Frequently asked questions are valuable for practical investor inquiries and real-world language patterns. FAQ sources include:

- Mutual fund FAQ pages
- SIP and investment planning guides
- Product comparison and tax treatment explanations

## Cleaning Strategy

Cleaning will focus on converting raw source content into model-ready text while preserving domain meaning.

Steps:

1. Convert all text to lowercase.
2. Normalize whitespace and line breaks.
3. Remove URLs and web artifacts.
4. Strip page numbers and repeated header/footer markers.
5. Collapse excessive punctuation.
6. Remove duplicate lines.
7. Ensure final output is stored as one cleaned text file per source.

## Chunking Strategy

The dataset will be chunked into manageable segments for tokenizer training and retrieval indexing.

- Use fixed-size or sliding-window chunking for long documents.
- Preserve sentence boundaries where possible.
- Add overlap between chunks to maintain context.
- Store chunks in `data/chunks/` for later embedding and retrieval.

## Tokenizer Strategy

Tokenizer training will use a custom tokenizer trained from scratch on the domain corpus.

- Train a BPE tokenizer using only the cleaned dataset.
- Use a vocabulary size appropriate for financial text (e.g. 30K-50K tokens).
- Preserve special tokens such as `<pad>`, `<unk>`, `<bos>`, and `<eos>`.
- Avoid pretrained tokenizers or external model vocabularies.

## Risks

- Content sparsity in the mutual fund domain may limit vocabulary coverage.
- Web pages may change structure, causing scraper failures.
- PDFs may include scanned images or non-extractable content.
- Cleaning may accidentally remove important financial terminology.

## Expected Dataset Size

A reasonable initial dataset should target:

- 20-50 educational web pages from AMFI and regulatory sources
- 10-20 PDF documents and investor guides
- 100K+ words after cleaning and normalization
- Several hundred content chunks for the RAG pipeline

## Future Expansion

Future data collection may include:

- Mutual fund scheme documents, offer documents, and factsheets
- Annual reports and portfolio disclosures
- Expert analysis articles, fund manager commentary, and newsletters
- More SEBI circulars and investor alerts
- Industry literacy material from additional financial education sites

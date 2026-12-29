# LangChain, Retrieval and Vector Stores

Reference document for modules 3, 4, 6 and 7 of the Advanced Agentic AI track. It is also the document the student success team quotes when a learner asks why their retrieval returns the wrong passages.

## The ingestion pipeline

Ingestion has five steps and each one can ruin the next.

Loading takes a file and produces text plus metadata. The metadata matters as much as the text: source name, section, and a stable chunk identifier, because a citation without an identifier cannot be checked later.

Cleaning removes repeated headers, stray markup and page furniture. Curriculum documents are usually clean, transcripts are not.

Chunking splits the text into pieces small enough to embed and large enough to carry meaning. This programme uses a 500 token limit with 50 tokens of overlap as the default for curriculum prose. The overlap exists so a sentence that straddles a boundary is still readable in one of the two chunks. A 500 token chunk is roughly 350 English words; the overlap is roughly one paragraph sentence.

Embedding turns each chunk into a vector. The choice of embedding model sets the quality ceiling for everything downstream. A hosted embedding model is the production choice; a local hashing embedder is acceptable only as a stand-in, and it must be labelled as one, because it matches words rather than meaning.

Storage puts the vectors and the metadata into a vector database. Chroma is the default in this programme because it runs locally, persists to a directory, and supports a collection per index.

## Retrieval

Retrieval takes a query, embeds it the same way, and returns the nearest chunks with a distance. Two settings matter: how many chunks to return, and whether to filter by metadata. Returning five chunks is a reasonable default for curriculum questions; returning twenty usually adds noise and latency.

The team budget is 1000 milliseconds per retrieval, measured end to end. Anything slower causes the orchestrator to look unresponsive. In practice a local Chroma index answers in single digit milliseconds, and the budget exists to catch the case where an index was rebuilt badly or a network call crept into the retrieval path.

## Self-reflection and query reformulation

A single retrieval can miss. The agentic pattern taught in module 6 is a reflection step: after retrieving, decide whether the context actually covers the question, and if it does not, reformulate the query and search again.

A reflection step can be cheap and still honest. Check whether the retrieved text contains the terms the question depends on, and whether the best distance is within the range where the index usually answers well. If both checks fail, rewrite the query with the vocabulary the corpus uses. The loop has a hard limit of three attempts, after which the agent says plainly that the curriculum does not cover the question rather than inventing an answer.

## Prompt templates

A prompt template separates the instructions from the data. The template holds the role, the task, the constraints and the output shape; the variables hold the retrieved context and the learner's question. Keeping them apart is what makes a prompt reviewable and testable.

For a retrieval answer the template should require citations by source and chunk identifier, and should forbid claims that are not in the context. If the context is empty, the template must have an explicit branch that says so, because a model asked to answer from nothing will usually answer from memory.

## Output parsers and Pydantic

An output parser turns model text into a typed object. Pydantic is the tool used here: define the model, ask for JSON that matches it, validate on the way in, and treat a validation error as a failed generation rather than as data.

A parser model should be strict. A score field with a range, a list of feedback points with a minimum length, and a validator that refuses a pass flag which contradicts the score. Strictness at the boundary is what stops a malformed grade from reaching a learner.

## Chains versus graphs

A chain is a fixed sequence. A graph branches. Retrieval that always retrieves once and always answers is a chain. Retrieval that reflects, reformulates and retries is a graph, and the difference is not cosmetic: the second one can decide at runtime not to answer.

The programme's rule is to use a graph for anything with a decision in it, and a plain function or a short chain for anything without one.

## Measuring retrieval quality

Two measurements are expected in any project that ships retrieval. The first is latency per query, recorded on every call. The second is a small set of questions with known answers, run after every change to the index, checking that the right chunk still appears in the top results.

A retrieval change that improves one question and breaks three is common. Without the small set, nobody notices until a learner does.

## Failure modes worth naming

An index built from the wrong document set retrieves confidently from the wrong text. A chunk size that is too large dilutes the embedding and the nearest chunk stops being about the question. Overlap that is too small cuts sentences in half. Metadata that is missing makes citations useless. An embedding function that changes without rebuilding the index makes the stored vectors incomparable to the query vector, and the results look random.

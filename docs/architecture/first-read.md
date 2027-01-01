# The first read

A cold prompt of 200,000 tokens takes 20 to 90 seconds to read on an RTX 5090 Laptop, and most questions about it need a few passages.
With `BASALT_FIRST_READ=32768`, a question about a text of at least that many tokens is answered before all of the text is read. The
client sends the same request and gets the same kind of reply. A model that reads quicker can have a length of its own:
`BASALT_FIRST_READ=32768,Qwen4-35B-A3B=80000`.

1. **Choose.** The long texts are cut into passages of a few lines. Those that share the rarest words with the question are kept (BM25),
   with the lines around them, the heading above them and both ends of each text: about 6,000 tokens (`BASALT_FIRST_READ_SIZE`), 60 ms.
   Each gap is marked `[... not read yet ...]`.
2. **Answer, or ask for the rest.** The system prompt says what the marks mean, and that the model must write `READ_ALL` where the parts
   read do not settle the question, or where it is about the text as a whole. That word never reaches the client: the whole prompt is
   then read and answered as without this.
3. **Read the rest at rest.** Once the reply is sent and no request waits, the whole prompt is read, in pieces of about 4 seconds. A
   request stops the piece that runs; the ones before it stay. The next question finds the whole text in memory.

Read as they always were: requests with tools, a forced call, a grammar or a picture, an agent's turns, and a text the engine has already
read. `"first_read": false` in a request turns it off for that one.

With `BASALT_FIRST_READ_SWITCH=FILE` it is off until it is turned on: in the page's advanced settings, or with
`POST /api/first-read {"on": true}`. It counts from the next request, without a start.

## Measured

Olares One (RTX 5090 Laptop, 24 GB), 61 documents shuffled together, 199,000 tokens, 100 questions with one exact answer, temperature 0.
The right answer is a string; "asked" means the model wrote `READ_ALL`.

| the first answer | Muse Glimmer 1.5 | Qwen4-35B-A3B | NemoChonk Nano |
|---|---:|---:|---:|
| one fact: right / asked / wrong | 96 / 4 / 0 | 95 / 5 / 0 | 94 / 5 / 1 |
| two facts in one question, 50 | 35 / 14 / 1 | 36 / 13 / 1 | 33 / 15 / 2 |
| the document that answers taken out, 50 | 50 asked | 48 asked, 2 said it is not there | 50 asked |
| reading the whole text first instead | 81 to 90 s | 22 s | 41 s |

Through the API on Muse, every question on a library in a new order, so that nothing of it is in memory: 97 of 100 right, as many as with
the whole text read first (the three others are right answers without their unit or spelt otherwise). The whole answer takes 2.2 s in the
median and 7.7 s on average; 7 questions had the whole text read and took up to 98 s.

## What it does not do

- It finds passages by words. A question in another language than the text, or in quite other words, is asked for the rest more often,
  which costs what a whole read costs (French questions on English texts: 50 of 60 answered right, 6 asked, 1 wrong).
- A count can be taken for a fact: "how many of the documents are about moons of Uranus?" got an answer from Qwen4 and Nano, not `READ_ALL`.
- Where the model asks for the rest, the first read's 1 to 2 seconds are lost.
- Reading at rest keeps the card busy for as long as the whole read takes.

## Prior work

Choosing passages by words is what retrieval does; here no index is kept, and the whole text still ends up in memory. Speculative prefill
(2502.02789) leaves out tokens for good. Pichay (2603.09023) treats a model that asks again for evicted context as a page fault.

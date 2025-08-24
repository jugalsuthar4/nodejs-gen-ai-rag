// app.js
import fs from "fs";
import path from "path";
import express from "express";

import { Document } from "@langchain/core/documents";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";

import 'dotenv/config'
// Gemini (LangChain)
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings
} from "@langchain/google-genai";

// Vector stores
import { MemoryVectorStore } from "langchain/vectorstores/memory";
// Pinecone (optional prod):
// import { Pinecone } from "@pinecone-database/pinecone";
// import { PineconeStore } from "@langchain/pinecone";

// --- config ---
const DATA_DIR = path.join(process.cwd(), "data");
const readJSON = (f) => JSON.parse(fs.readFileSync(path.join(DATA_DIR, f), "utf-8"));
const USE_PINECONE =false

const app = express();
app.use(express.json({ limit: "1mb" }));

let DOCS = readJSON("docs.json");
let SYMPTOMS = readJSON("symptoms.json");

// ----- build docs -----
function makeDocs(docs) {
  return docs.map(
    (d) =>
      new Document({
        pageContent: `${d.title}\n\n${d.text}`,
        metadata: { id: d.id, scope: "doc" },
      })
  );
}

function userSymptomSnippets(userId) {
  const logs = SYMPTOMS.filter((s) => s.userId === userId && s.status === "confirmed");
  const snips = [];
  for (const log of logs) for (const s of log.symptoms || []) {
    snips.push(`Symptom: ${s.name} | Category: ${s.category}${typeof s.value === "number" ? ` | Severity: ${s.value}` : ""}`);
  }
  return snips.map((t, i) => new Document({ pageContent: t, metadata: { id: `u_${i}`, scope: "symptom" } }));
}

// ----- embeddings & vector store -----
const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "text-embedding-004", // Gemini embeddings
});

async function buildVectorStore(baseDocs) {
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 600, chunkOverlap: 60 });
  const split = await splitter.splitDocuments(baseDocs);

  if (USE_PINECONE) {
    // ---- Pinecone (production) ----
    // const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
    // const index = pc.Index(process.env.PINECONE_INDEX);
    // await PineconeStore.fromDocuments(split, embeddings, { pineconeIndex: index, namespace: "kb" });
    // return new PineconeStore(embeddings, { pineconeIndex: index, namespace: "kb" });
    throw new Error("Pinecone code is commented. Uncomment to use.");
  }

  // ---- Local memory (testing) ----
  return await MemoryVectorStore.fromDocuments(split, embeddings);
}

let baseVectorStore = await buildVectorStore(makeDocs(DOCS));

app.post("/reload", async (_req, res) => {
  DOCS = readJSON("docs.json");
  SYMPTOMS = readJSON("symptoms.json");
  baseVectorStore = await buildVectorStore(makeDocs(DOCS));
  res.json({ ok: true });
});

app.post("/ask", async (req, res) => {
  const { userId = null, question } = req.body || {};
  if (!question) return res.status(400).json({ error: "question is required" });

  // Per-request store includes user symptom docs as contexț
  let store;
  if (USE_PINECONE) {
    // With Pinecone you’d reuse the same store; add symptoms as separate namespace or pre-embed per user.
    // For demo, we’ll just retrieve from base index and add symptoms only to prompt (not embedded).
    store = baseVectorStore;
  } else {
    // Clone memory vectors and append symptom docs
    store = await MemoryVectorStore.fromExistingIndex(embeddings);
    store.memoryVectors = [...baseVectorStore.memoryVectors];
    if (userId) {
      const snips = userSymptomSnippets(userId);
      if (snips.length) await store.addDocuments(snips);
    }
  }

  const retriever = store.asRetriever(4);
  const relevant = await retriever.getRelevantDocuments(question);

  const context = relevant
    .map((d, i) => `[#${i + 1} ${d.metadata.scope}] ${d.pageContent}`.slice(0, 800))
    .join("\n\n");

  const model = new ChatGoogleGenerativeAI({
    model: "gemini-2.0-flash", // fast & good for answers
    temperature: 0.2
  });

  const prompt = ChatPromptTemplate.fromTemplate(`
You are a careful women's health assistant. Use ONLY the provided CONTEXT.
If info is missing, say "I may need more information."
Answer briefly (<= 8 lines) with 3–5 actionable steps and a gentle disclaimer for serious symptoms.

QUESTION:
{question}

CONTEXT (docs + symptoms):
{context}
`.trim());

  const chain = prompt.pipe(model).pipe(new StringOutputParser());
  const answer = await chain.invoke({ question, context });

  res.json({
    answer,
    retrieved: relevant.map((d) => ({ id: d.metadata.id, scope: d.metadata.scope })),
  });
});

app.listen(3000, () => console.log("LangChain + Gemini RAG on http://localhost:3000"));

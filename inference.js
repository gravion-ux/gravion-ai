"use strict";
/* Gravion browser inference.
   Mirrors the Python v3 specialist scoring in gravion_ai/core_model.py:
   tokenize -> exact prompt lookup -> n-gram features -> dequantized
   direct/embedding/classifier weights -> coverage-scaled margin ->
   discriminative-evidence gate -> threshold fallback. */

const STOPWORDS = new Set([
  "a", "an", "the", "for", "of", "to", "in", "on", "at",
  "my", "our", "your", "me", "i", "is", "are", "do",
  "does", "did", "how", "what", "can", "could", "please",
  "with", "and", "or", "it", "this", "that", "be", "am",
  "was", "were", "will", "would", "should", "you", "we",
  "they", "he", "she", "his", "her", "their", "its",
  "from", "by", "as", "into", "about", "over", "after",
  "before", "when",
]);

function tokenize(text) {
  return String(text).toLowerCase().match(/[a-z0-9]+/g) || [];
}

function normalizedText(text) {
  return tokenize(text).join(" ");
}

function featureTerms(prompt) {
  const tokens = tokenize(prompt);
  const terms = new Set(tokens);
  for (let i = 0; i + 1 < tokens.length; i++) terms.add(tokens[i] + " " + tokens[i + 1]);
  for (let i = 0; i + 2 < tokens.length; i++) terms.add(tokens[i] + " " + tokens[i + 1] + " " + tokens[i + 2]);
  return Array.from(terms).sort();
}

function dequantize(block, expected) {
  let raw;
  if (typeof Buffer !== "undefined") {
    raw = Buffer.from(block.data, "base64");
  } else {
    const binary = atob(block.data);
    raw = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) raw[i] = binary.charCodeAt(i);
  }
  if (raw.length !== expected) {
    throw new Error("quantized weights have " + raw.length + " values, expected " + expected);
  }
  const out = new Float32Array(expected);
  const scale = block.scale;
  for (let i = 0; i < expected; i++) {
    const b = raw[i];
    out[i] = (b > 127 ? b - 256 : b) * scale;
  }
  return out;
}

class GravionBrowserModel {
  constructor(artifact) {
    this.artifact = artifact;
    this.id = artifact.id;
    this.classes = artifact.classes;
    this.dim = artifact.dim;
    this.numClasses = this.classes.length;
    this.vocabulary = new Set(artifact.vocabulary || []);
    this.featureIndex = new Map();
    artifact.features.forEach((feature, index) => this.featureIndex.set(feature, index));
    this.bias = artifact.bias;
    this.exact = artifact.exact_prompts || {};
    const numFeatures = artifact.features.length;
    this.direct = dequantize(artifact.direct, numFeatures * this.numClasses);
    this.embedding = dequantize(artifact.embedding, numFeatures * this.dim);
    this.classifier = dequantize(artifact.classifier, this.numClasses * this.dim);
    this._tokenClassCounts = null;
  }

  tokenClassCounts() {
    if (this._tokenClassCounts) return this._tokenClassCounts;
    const counts = new Map();
    for (const [prompt, classIndex] of Object.entries(this.exact)) {
      if (!Number.isInteger(classIndex)) continue;
      for (const token of new Set(prompt.split(" "))) {
        if (!counts.has(token)) counts.set(token, new Set());
        counts.get(token).add(classIndex);
      }
    }
    const result = new Map();
    for (const [token, classes] of counts) result.set(token, classes.size);
    this._tokenClassCounts = result;
    return result;
  }

  score(prompt) {
    const normalized = normalizedText(prompt);
    if (normalized && Object.prototype.hasOwnProperty.call(this.exact, normalized)) {
      const hit = this.exact[normalized];
      if (Number.isInteger(hit)) return { completion: this.classes[hit], confidence: 1.0, exact: true };
    }

    const tokens = tokenize(prompt);
    if (tokens.length < 2 || !tokens.some((token) => this.vocabulary.has(token))) {
      return { completion: null, confidence: 0.0, exact: false };
    }

    const terms = featureTerms(prompt);
    const featureIds = [];
    for (const term of terms) {
      if (this.featureIndex.has(term)) featureIds.push(this.featureIndex.get(term));
    }
    if (!featureIds.length) return { completion: null, confidence: 0.0, exact: false };

    const hasDigit = (term) => /[0-9]/.test(term);
    const contentTerms = terms.filter((term) => !hasDigit(term));
    let coverage;
    if (contentTerms.length) {
      const known = contentTerms.filter((term) => this.featureIndex.has(term)).length;
      coverage = known / contentTerms.length;
    } else {
      coverage = featureIds.length / terms.length;
    }

    const dim = this.dim;
    const numClasses = this.numClasses;
    const hidden = new Float64Array(dim);
    for (const featureId of featureIds) {
      const base = featureId * dim;
      for (let j = 0; j < dim; j++) hidden[j] += this.embedding[base + j];
    }
    const inv = 1.0 / featureIds.length;
    for (let j = 0; j < dim; j++) hidden[j] *= inv;

    const directLogits = new Float64Array(numClasses);
    for (const featureId of featureIds) {
      const base = featureId * numClasses;
      for (let c = 0; c < numClasses; c++) directLogits[c] += this.direct[base + c];
    }

    const logits = new Float64Array(numClasses);
    for (let c = 0; c < numClasses; c++) {
      const base = c * dim;
      let total = this.bias[c] + directLogits[c] * inv;
      for (let j = 0; j < dim; j++) total += this.classifier[base + j] * hidden[j];
      logits[c] = total;
    }

    let best = 0;
    for (let i = 1; i < numClasses; i++) if (logits[i] > logits[best]) best = i;
    const top = logits[best];
    if (top <= 0) return { completion: this.classes[best], confidence: 0.0, exact: false };
    let second = 0.0;
    let runnerUp = best;
    let seenOther = false;
    for (let i = 0; i < numClasses; i++) {
      if (i === best) continue;
      if (!seenOther || logits[i] > second) { second = logits[i]; runnerUp = i; seenOther = true; }
    }
    const margin = Math.max(0.0, top - second);
    const confidence = (margin / (1.0 + margin)) * coverage;

    const tokenClasses = this.tokenClassCounts();
    const scaffoldLimit = Math.min(Math.max(2, Math.floor(numClasses / 5)), 25);
    const contribution = (featureId, classIndex) => {
      let value = this.direct[featureId * numClasses + classIndex];
      for (let j = 0; j < dim; j++) {
        value += this.embedding[featureId * dim + j] * this.classifier[classIndex * dim + j];
      }
      return value;
    };
    const positive = [];
    for (const term of terms) {
      if (term.includes(" ") || STOPWORDS.has(term) || !this.featureIndex.has(term)) continue;
      if ((tokenClasses.get(term) || 0) > scaffoldLimit) continue;
      const featureId = this.featureIndex.get(term);
      const spread = contribution(featureId, best) - contribution(featureId, runnerUp);
      if (spread > 0) positive.push(spread);
    }
    let discriminative = 0;
    if (positive.length) {
      const strongest = Math.max(...positive);
      discriminative = positive.filter((spread) => spread >= 0.5 * strongest).length;
    }
    let contentNgrams = 0;
    for (const term of terms) {
      if (!term.includes(" ") || !this.featureIndex.has(term)) continue;
      const carries = term.split(" ").some(
        (token) => !STOPWORDS.has(token) && (tokenClasses.get(token) || 0) <= scaffoldLimit
      );
      if (carries) contentNgrams += 1;
    }
    const hasDigitTerm = terms.some(hasDigit);
    if (hasDigitTerm && discriminative >= 1) {
      return { completion: this.classes[best], confidence, exact: false };
    }
    if (discriminative < 2 && (contentNgrams < 1 || contentNgrams + discriminative < 2)) {
      return { completion: this.classes[best], confidence: 0.0, exact: false };
    }
    return { completion: this.classes[best], confidence, exact: false };
  }

  predict(prompt, threshold = 0.30) {
    const result = this.score(prompt);
    if (result.completion !== null && result.confidence >= threshold) return result;
    return { completion: null, confidence: result.confidence, exact: result.exact };
  }
}

const GravionInference = { tokenize, normalizedText, featureTerms, dequantize, GravionBrowserModel };
if (typeof module !== "undefined" && module.exports) module.exports = GravionInference;
if (typeof window !== "undefined") window.GravionInference = GravionInference;

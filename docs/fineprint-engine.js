/**
 * FinePrint-Tiny — Zero-Dependency Pure-JS Offline Inference Engine (FPT2, v0.1.0)
 *
 * Works in browsers, Chrome/Edge Manifest V3 content scripts (zero WASM / zero
 * eval / strict-CSP safe), and Node.js. Parses compact `FPT2` binary (<500 KB)
 * with zero-collision sorted u32 FNV-1a lexical tables and returns exact logits,
 * probabilities, risk score, and per-class word-level attention highlights.
 *
 * Copyright (c) 2026 Andrew Ivory (MIT License)
 */

(function (globalScope) {
  "use strict";

  const FNV_OFFSET = 2166136261;
  const FNV_PRIME = 16777619;

  const CLASS_NAMES = [
    "Limitation of liability",
    "Unilateral termination",
    "Unilateral change",
    "Content removal",
    "Contract by using",
    "Choice of law",
    "Jurisdiction",
    "Arbitration",
  ];

  const CLASS_SHORT_NAMES = [
    "Liability",
    "Termination",
    "Uni. Change",
    "Content Rem.",
    "Use = Agree",
    "Choice of Law",
    "Jurisdiction",
    "Arbitration",
  ];

  const PLAIN_ENGLISH = [
    "Tries to cap or erase the company's legal responsibility if their service harms you or loses your data.",
    "Lets the company close or suspend your account at any time, sometimes without a reason or advance notice.",
    "Allows the company to rewrite these rules whenever it wants, even unilaterally after you signed up.",
    "Gives the company broad power to delete or hide content you posted, often without warning or appeal.",
    "Claims that simply visiting or using the site binds you to the full contract, even without clicking Agree.",
    "Forces disputes to be decided under a specific state or country's laws, which may weaken your local consumer rights.",
    "Requires any lawsuit to be filed in courts chosen by the company, often far from where you live.",
    "Forces you into private arbitration instead of public court — and often blocks class-action lawsuits.",
  ];

  const UNICODE_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u2026": " ",
  };

  const ABBREV_SET = new Set([
    "inc", "ltd", "llc", "corp", "co", "vs", "v", "mr", "mrs", "ms", "dr",
    "prof", "no", "sec", "art", "par", "para", "ch", "fig", "al", "etc",
    "e.g", "i.e", "u.s", "u.k", "e.u",
  ]);

  function fnv1a32(asciiStr) {
    let h = FNV_OFFSET >>> 0;
    for (let i = 0; i < asciiStr.length; i++) {
      h ^= asciiStr.charCodeAt(i) & 0xff;
      h = Math.imul(h, FNV_PRIME) >>> 0;
    }
    return h >>> 0;
  }

  function bsearchU32(arr, target) {
    let lo = 0;
    let hi = arr.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = arr[mid];
      if (v === target) return mid;
      if (v < target) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  }

  function normalizeText(text) {
    if (!text) return "";
    let out = "";
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      const mapped = UNICODE_MAP[ch] !== undefined ? UNICODE_MAP[ch] : ch;
      const code = mapped.charCodeAt(0);
      if (code >= 65 && code <= 90) {
        out += String.fromCharCode(code + 32);
      } else if (code >= 32 && code <= 126) {
        out += mapped;
      } else {
        out += " ";
      }
    }
    return out;
  }

  function tokenizeWords(text, maxLen) {
    const norm = normalizeText(text);
    const tokens = [];
    const re = /[a-z0-9']+/g;
    let m;
    while ((m = re.exec(norm)) !== null) {
      let tok = m[0];
      let s = 0;
      let e = tok.length;
      while (s < e && tok.charCodeAt(s) === 39) s++;
      while (e > s && tok.charCodeAt(e - 1) === 39) e--;
      if (e > s) {
        tokens.push(tok.slice(s, e));
        if (tokens.length >= maxLen) break;
      }
    }
    return tokens;
  }

  function char4gramBuckets(word, vChar) {
    const padded = "<" + word + ">";
    if (padded.length < 4) {
      return [fnv1a32(padded) % vChar];
    }
    const out = new Array(padded.length - 3);
    for (let i = 0; i <= padded.length - 4; i++) {
      out[i] = fnv1a32(padded.slice(i, i + 4)) % vChar;
    }
    return out;
  }

  function splitClauses(docText, minChars = 18) {
    if (!docText || !docText.trim()) return [];
    const blocks = docText.split(/(?:\r?\n\s*)+|(?:\s*\u2022\s*)/);
    const clauses = [];
    for (let b = 0; b < blocks.length; b++) {
      const blk = blocks[b].replace(/\s+/g, " ").trim();
      if (!blk) continue;
      let start = 0;
      const n = blk.length;
      let i = 0;
      while (i < n) {
        const ch = blk[i];
        if ((ch === "." || ch === "!" || ch === "?" || ch === ";") && (i + 1 === n || blk[i + 1] === " ")) {
          const cand = blk.slice(start, i + 1).trim();
          let isAbbrev = false;
          if (ch === ".") {
            const lm = cand.match(/([A-Za-z.]+)\.$/);
            if (lm) {
              const lw = lm[1].toLowerCase().replace(/^\.+|\.+$/g, "");
              if (ABBREV_SET.has(lw) || (lw.length === 1 && lw >= "a" && lw <= "z") || /^\d+$/.test(lw)) {
                isAbbrev = true;
              }
            }
          }
          let j = i + 1;
          while (j < n && blk[j] === " ") j++;
          const nextCh = j < n ? blk[j] : "";
          const nextOk = j >= n || (nextCh >= "A" && nextCh <= "Z") || nextCh === '"' || nextCh === "'" || nextCh === "(" || ch === ";";
          if (!isAbbrev && nextOk && cand.length >= minChars) {
            clauses.push(cand);
            start = j;
            i = j;
            continue;
          }
        }
        i++;
      }
      const rem = blk.slice(start).trim();
      if (rem.length >= minChars) clauses.push(rem);
    }
    return clauses;
  }

  class FinePrintEngine {
    constructor(buffer) {
      const bytes =
        buffer instanceof Uint8Array
          ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
          : new Uint8Array(buffer);
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

      const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
      const version = dv.getUint32(4, true);
      if (magic !== "FPT2" || version !== 2) {
        throw new Error(`Invalid FinePrint-Tiny model header: ${magic} v${version}`);
      }

      this.vWord = dv.getUint32(8, true);
      this.vChar = dv.getUint32(12, true);
      this.dWord = dv.getUint32(16, true);
      this.dChar = dv.getUint32(20, true);
      this.dIn = this.dWord + this.dChar;
      this.dHidden = dv.getUint32(24, true);
      this.numClasses = dv.getUint32(28, true);
      this.maxLen = dv.getUint32(32, true);
      this.dMlp = dv.getUint32(36, true);
      this.kLexW = dv.getUint32(40, true);
      this.kLexC = dv.getUint32(44, true);
      const vocabBytesLen = dv.getUint32(48, true);
      this.flags = dv.getUint32(52, true);
      let off = 56;

      const decoder = new TextDecoder("utf-8");
      const vocabText = decoder.decode(bytes.subarray(off, off + vocabBytesLen));
      const vocabList = vocabText.split("\n");
      if (vocabList.length !== this.vWord) {
        throw new Error(`Vocab length mismatch: ${vocabList.length} vs ${this.vWord}`);
      }
      this.vocab = vocabList;
      this.tokenToId = new Map();
      for (let i = 0; i < vocabList.length; i++) {
        this.tokenToId.set(vocabList[i], i);
      }
      off += vocabBytesLen + ((4 - (vocabBytesLen % 4)) % 4);

      const readF32 = (count) => {
        const out = new Float32Array(count);
        for (let i = 0; i < count; i++) out[i] = dv.getFloat32(off + i * 4, true);
        off += count * 4;
        return out;
      };

      const readU32 = (count) => {
        const out = new Uint32Array(count);
        for (let i = 0; i < count; i++) out[i] = dv.getUint32(off + i * 4, true);
        off += count * 4;
        return out;
      };

      const readIdfU8 = (count) => {
        const mn = dv.getFloat32(off, true);
        const sc = dv.getFloat32(off + 4, true);
        off += 8;
        const out = new Float32Array(count);
        for (let i = 0; i < count; i++) out[i] = mn + bytes[off + i] * sc;
        off += count;
        if (off % 4) off += 4 - (off % 4);
        return out;
      };

      const readQMat = (rows, cols) => {
        const scales = readF32(rows);
        const total = rows * cols;
        const out = new Float32Array(total);
        for (let r = 0; r < rows; r++) {
          const s = scales[r];
          const base = r * cols;
          for (let c = 0; c < cols; c++) {
            out[base + c] = dv.getInt8(off + base + c) * s;
          }
        }
        off += total;
        if (off % 4) off += 4 - (off % 4);
        return out;
      };

      this.thresholds = readF32(this.numClasses);
      this.lexWKeys = readU32(this.kLexW);
      this.lexCKeys = readU32(this.kLexC);
      this.idfW = readIdfU8(this.kLexW);
      this.idfC = readIdfU8(this.kLexC);

      const di = this.dIn;
      const dh = this.dHidden;
      const dm = this.dMlp;
      const nc = this.numClasses;
      const lexDim = this.kLexW + this.kLexC;

      this.eWord = readQMat(this.vWord, this.dWord);
      this.eChar = readQMat(this.vChar, this.dChar);
      this.conv3W = readQMat(di, 3);
      this.conv3B = readF32(di);
      this.conv5W = readQMat(di, 5);
      this.conv5B = readF32(di);
      this.pwW = readQMat(dh, 2 * di);
      this.pwB = readF32(dh);
      this.skipW = readQMat(dh, di);
      this.skipB = readF32(dh);
      this.normGamma = readF32(dh);
      this.normBeta = readF32(dh);
      this.attnQ = readQMat(nc, dh);
      this.headW1 = readQMat(dm, dh);
      this.headB1 = readF32(dm);
      this.headW2 = readQMat(nc, dm);
      this.headB2 = readF32(nc);
      this.lexW = readQMat(nc, lexDim);
      this.lexB = readF32(nc);
      this.lexDim = lexDim;
      this.modelBytes = bytes.byteLength;
    }

    encodeSingle(text) {
      const tokens = tokenizeWords(text, this.maxLen);
      const T = tokens.length;
      const wordIds = new Int32Array(T);
      const bigramIds = new Int32Array(T);
      const charIds = new Array(T);
      const cntW = new Map();
      const cntC = new Map();

      for (let t = 0; t < T; t++) {
        const w = tokens[t];
        wordIds[t] = this.tokenToId.has(w) ? this.tokenToId.get(w) : 1;

        let bid = 0;
        if (t + 1 < T) {
          const bk = w + "_" + tokens[t + 1];
          if (this.tokenToId.has(bk)) bid = this.tokenToId.get(bk);
          const idxB = bsearchU32(this.lexWKeys, fnv1a32("B:" + bk));
          if (idxB >= 0) cntW.set(idxB, (cntW.get(idxB) || 0) + 1);
        }
        bigramIds[t] = bid;

        const idxW = bsearchU32(this.lexWKeys, fnv1a32("W:" + w));
        if (idxW >= 0) cntW.set(idxW, (cntW.get(idxW) || 0) + 1);

        charIds[t] = char4gramBuckets(w, this.vChar);

        const p = "<" + w + ">";
        const plen = p.length;
        for (let ng = 3; ng <= 5; ng++) {
          if (plen >= ng) {
            const pref = "C" + ng + ":";
            for (let k = 0; k <= plen - ng; k++) {
              const idxC = bsearchU32(this.lexCKeys, fnv1a32(pref + p.slice(k, k + ng)));
              if (idxC >= 0) cntC.set(idxC, (cntC.get(idxC) || 0) + 1);
            }
          }
        }
      }

      const lexIdx = [];
      const lexVal = [];

      let wNsq = 0.0;
      const wStart = 0;
      cntW.forEach((cnt, idx) => {
        const v = (1.0 + Math.log(cnt)) * this.idfW[idx];
        lexIdx.push(idx);
        lexVal.push(v);
        wNsq += v * v;
      });
      if (wNsq > 0.0) {
        const inv = 1.0 / Math.sqrt(wNsq);
        for (let i = wStart; i < lexVal.length; i++) lexVal[i] *= inv;
      }

      const cStart = lexVal.length;
      let cNsq = 0.0;
      const cOff = this.kLexW;
      cntC.forEach((cnt, idx) => {
        const v = (1.0 + Math.log(cnt)) * this.idfC[idx];
        lexIdx.push(cOff + idx);
        lexVal.push(v);
        cNsq += v * v;
      });
      if (cNsq > 0.0) {
        const inv = 1.0 / Math.sqrt(cNsq);
        for (let i = cStart; i < lexVal.length; i++) lexVal[i] *= inv;
      }

      return { tokens, wordIds, bigramIds, charIds, lexIdx, lexVal };
    }

    predict(text) {
      const { tokens, wordIds, bigramIds, charIds, lexIdx, lexVal } = this.encodeSingle(text);
      const T = tokens.length;
      const dw = this.dWord;
      const dc = this.dChar;
      const di = this.dIn;
      const dh = this.dHidden;
      const dm = this.dMlp;
      const nc = this.numClasses;
      const lexDim = this.lexDim;

      if (T === 0) {
        const logits = new Float32Array(nc);
        const probs = new Float32Array(nc);
        const labels = new Int32Array(nc);
        for (let c = 0; c < nc; c++) {
          let s = this.lexB[c] + this.headB2[c];
          const w2Base = c * dm;
          for (let j = 0; j < dm; j++) {
            const b1 = this.headB1[j];
            if (b1 > 0) s += b1 * this.headW2[w2Base + j];
          }
          logits[c] = s;
          const cl = Math.max(-30, Math.min(30, s));
          probs[c] = 1.0 / (1.0 + Math.exp(-cl));
          labels[c] = probs[c] >= this.thresholds[c] ? 1 : 0;
        }
        return {
          tokens: [],
          logits: Array.from(logits),
          probs: Array.from(probs),
          labels: Array.from(labels),
          isUnfair: labels.some((v) => v === 1),
          riskScore: 0,
          explanations: [],
          attn: [],
        };
      }

      const x = new Float32Array(T * di);
      for (let t = 0; t < T; t++) {
        const xBase = t * di;
        const wBase = wordIds[t] * dw;
        const bid = bigramIds[t];
        const bBase = bid >= 2 ? bid * dw : -1;
        for (let j = 0; j < dw; j++) {
          let v = this.eWord[wBase + j];
          if (bBase >= 0) v += this.eWord[bBase + j];
          x[xBase + j] = v;
        }
        const cb = charIds[t];
        if (cb.length > 0) {
          const invC = 1.0 / cb.length;
          for (let k = 0; k < cb.length; k++) {
            const cBase = cb[k] * dc;
            for (let j = 0; j < dc; j++) x[xBase + dw + j] += this.eChar[cBase + j];
          }
          for (let j = 0; j < dc; j++) x[xBase + dw + j] *= invC;
        }
      }

      const h = new Float32Array(T * dh);
      const cCat = new Float32Array(2 * di);
      const twoDi = 2 * di;
      for (let t = 0; t < T; t++) {
        for (let j = 0; j < di; j++) {
          let a3 = this.conv3B[j];
          const w3Base = j * 3;
          for (let k = 0; k < 3; k++) {
            const src = t + k - 1;
            if (src >= 0 && src < T) a3 += x[src * di + j] * this.conv3W[w3Base + k];
          }
          cCat[j] = a3;

          let a5 = this.conv5B[j];
          const w5Base = j * 5;
          for (let k = 0; k < 5; k++) {
            const src = t + k - 2;
            if (src >= 0 && src < T) a5 += x[src * di + j] * this.conv5W[w5Base + k];
          }
          cCat[di + j] = a5;
        }

        const hBase = t * dh;
        const xBase = t * di;
        let mean = 0.0;
        for (let o = 0; o < dh; o++) {
          let s = this.pwB[o] + this.skipB[o];
          const pwBase = o * twoDi;
          for (let j = 0; j < twoDi; j++) s += cCat[j] * this.pwW[pwBase + j];
          const skBase = o * di;
          for (let j = 0; j < di; j++) s += x[xBase + j] * this.skipW[skBase + j];
          if (s < 0.0) s = 0.0;
          h[hBase + o] = s;
          mean += s;
        }
        mean /= dh;
        let varSum = 0.0;
        for (let o = 0; o < dh; o++) {
          const d = h[hBase + o] - mean;
          varSum += d * d;
        }
        const invStd = 1.0 / Math.sqrt(varSum / dh + 1e-5);
        for (let o = 0; o < dh; o++) {
          h[hBase + o] = (h[hBase + o] - mean) * invStd * this.normGamma[o] + this.normBeta[o];
        }
      }

      const invSqrtD = 1.0 / Math.sqrt(dh);
      const logits = new Float32Array(nc);
      const probs = new Float32Array(nc);
      const labels = new Int32Array(nc);
      const attnAll = new Array(nc);
      const z = new Float32Array(dh);
      const explanations = [];

      for (let c = 0; c < nc; c++) {
        const qBase = c * dh;
        const scores = new Float32Array(T);
        let maxS = -Infinity;
        for (let t = 0; t < T; t++) {
          const hBase = t * dh;
          let dot = 0.0;
          for (let o = 0; o < dh; o++) dot += this.attnQ[qBase + o] * h[hBase + o];
          dot *= invSqrtD;
          scores[t] = dot;
          if (dot > maxS) maxS = dot;
        }
        let sumExp = 0.0;
        for (let t = 0; t < T; t++) {
          const e = Math.exp(scores[t] - maxS);
          scores[t] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        for (let t = 0; t < T; t++) scores[t] *= invSum;
        attnAll[c] = Array.from(scores);

        z.fill(0.0);
        for (let t = 0; t < T; t++) {
          const wt = scores[t];
          const hBase = t * dh;
          for (let o = 0; o < dh; o++) z[o] += wt * h[hBase + o];
        }

        let seqLogit = this.headB2[c];
        const w2Base = c * dm;
        for (let j = 0; j < dm; j++) {
          let m = this.headB1[j];
          const w1Base = j * dh;
          for (let o = 0; o < dh; o++) m += z[o] * this.headW1[w1Base + o];
          if (m > 0.0) seqLogit += m * this.headW2[w2Base + j];
        }

        let lexLogit = this.lexB[c];
        const lwBase = c * lexDim;
        for (let i = 0; i < lexIdx.length; i++) {
          lexLogit += this.lexW[lwBase + lexIdx[i]] * lexVal[i];
        }

        const total = seqLogit + lexLogit;
        logits[c] = total;
        const cl = Math.max(-30, Math.min(30, total));
        const p = 1.0 / (1.0 + Math.exp(-cl));
        probs[c] = p;
        const thr = this.thresholds[c];
        labels[c] = p >= thr ? 1 : 0;

        if (labels[c] === 1) {
          const idxArr = Array.from({ length: T }, (_, idx) => idx);
          idxArr.sort((a, b) => scores[b] - scores[a]);
          const topTokens = idxArr.slice(0, 6).map((ti) => ({
            token: tokens[ti],
            index: ti,
            weight: scores[ti],
          }));
          explanations.push({
            classId: c,
            name: CLASS_NAMES[c],
            shortName: CLASS_SHORT_NAMES[c],
            prob: p,
            threshold: thr,
            plainEnglish: PLAIN_ENGLISH[c],
            topTokens,
          });
        }
      }

      const isUnfair = explanations.length > 0;
      return {
        tokens,
        logits: Array.from(logits),
        probs: Array.from(probs),
        labels: Array.from(labels),
        isUnfair,
        riskScore: Math.round(Math.min(100, (isUnfair ? 45 : 0) + Math.max(...probs) * 55)),
        explanations,
        attn: attnAll,
      };
    }

    scanDocument(documentText) {
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const clauses = splitClauses(documentText);
      const results = [];
      const categoryCounts = new Array(this.numClasses).fill(0);
      let flaggedCount = 0;

      for (let i = 0; i < clauses.length; i++) {
        const pred = this.predict(clauses[i]);
        if (pred.isUnfair) flaggedCount++;
        for (let c = 0; c < this.numClasses; c++) {
          if (pred.labels[c] === 1) categoryCounts[c]++;
        }
        results.push({ index: i, text: clauses[i], ...pred });
      }

      const elapsedMs =
        (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
      const riskLevel =
        flaggedCount === 0
          ? "Low"
          : flaggedCount <= 2
            ? "Moderate"
            : flaggedCount <= 5
              ? "High"
              : "Critical";
      const overallScore = Math.min(
        100,
        flaggedCount * 14 + categoryCounts.filter((c) => c > 0).length * 8
      );

      return {
        totalClauses: clauses.length,
        flaggedCount,
        categoryCounts,
        overallScore,
        riskLevel,
        elapsedMs,
        clauses: results,
      };
    }
  }

  const exported = {
    FinePrintEngine,
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    PLAIN_ENGLISH,
    normalizeText,
    tokenizeWords,
    char4gramBuckets,
    fnv1a32,
    splitClauses,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    globalScope.FinePrintTiny = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);

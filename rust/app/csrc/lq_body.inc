typedef struct LqClause { int size, lbd, learnt; float act; int lits[]; } LqClause;
typedef struct { LqClause *c; int blocker; } LqWatch;
typedef struct { LqWatch *a; int n, cap; } LqWList;

typedef struct {
   int nv, ok;
   LqWList *watches;
   int8_t *assigns;               /* per variable: 1 true, -1 false, 0 unassigned */
   int *level; LqClause **reason; int8_t *phase; uint8_t *seen;
   double *act; double varInc, claInc;
   int *heap, *heapPos, heapN;
   int *trail, trailN, qhead, *lim, nLim, limCap;
   LqClause **cls; int nCls, capCls;
   LqClause **lrn; int nLrn, capLrn;
   long conflicts, maxLrn;
   int *learntBuf, *clearBuf;
   int *lvlMark, markGen;                                        /* stamps for counting distinct decision levels (LBD) */
   char **chunks; int nChunks, capChunks; char *poolCur; size_t poolLeft;   /* arena for the problem clauses */
} LqSolver;

static inline int lqsVal(const LqSolver *s, int l) { int a = s->assigns[l >> 1]; return (l & 1) ? -a : a; }

static void lqsHeapUp(LqSolver *s, int i) {
   int v = s->heap[i];
   while (i > 0) {
      int p = (i - 1) >> 1;
      if (s->act[s->heap[p]] >= s->act[v]) break;
      s->heap[i] = s->heap[p]; s->heapPos[s->heap[i]] = i; i = p;
   }
   s->heap[i] = v; s->heapPos[v] = i;
}
static void lqsHeapDown(LqSolver *s, int i) {
   int v = s->heap[i];
   for (;;) {
      int c = 2 * i + 1;
      if (c >= s->heapN) break;
      if (c + 1 < s->heapN && s->act[s->heap[c + 1]] > s->act[s->heap[c]]) c++;
      if (s->act[s->heap[c]] <= s->act[v]) break;
      s->heap[i] = s->heap[c]; s->heapPos[s->heap[i]] = i; i = c;
   }
   s->heap[i] = v; s->heapPos[v] = i;
}
static inline void lqsHeapInsert(LqSolver *s, int v) {
   if (s->heapPos[v] >= 0) return;
   s->heap[s->heapN] = v; s->heapPos[v] = s->heapN; s->heapN++;
   lqsHeapUp(s, s->heapPos[v]);
}
static int lqsHeapPop(LqSolver *s) {
   int v = s->heap[0];
   s->heapN--;
   s->heapPos[v] = -1;
   if (s->heapN > 0) { s->heap[0] = s->heap[s->heapN]; s->heapPos[s->heap[0]] = 0; lqsHeapDown(s, 0); }
   return v;
}

static LqSolver *lqsNew(int nv) {
   LqSolver *s = (LqSolver*)calloc(1, sizeof(LqSolver));
   s->nv = nv; s->ok = 1; s->varInc = 1.0; s->claInc = 1.0;
   s->watches = (LqWList*)calloc(2 * (size_t)nv + 2, sizeof(LqWList));
   s->assigns = (int8_t*)calloc((size_t)nv + 1, 1);
   s->level = (int*)calloc((size_t)nv + 1, sizeof(int));
   s->reason = (LqClause**)calloc((size_t)nv + 1, sizeof(LqClause*));
   s->phase = (int8_t*)malloc((size_t)nv + 1);
   memset(s->phase, -1, (size_t)nv + 1);
   s->seen = (uint8_t*)calloc((size_t)nv + 1, 1);
   s->act = (double*)calloc((size_t)nv + 1, sizeof(double));
   s->heap = (int*)malloc(((size_t)nv + 1) * sizeof(int));
   s->heapPos = (int*)malloc(((size_t)nv + 1) * sizeof(int));
   for (int v = 0; v < nv; v++) s->heapPos[v] = -1;
   for (int v = 0; v < nv; v++) lqsHeapInsert(s, v);
   s->trail = (int*)malloc(((size_t)nv + 1) * sizeof(int));
   s->limCap = 64; s->lim = (int*)malloc(s->limCap * sizeof(int));
   s->learntBuf = (int*)malloc(((size_t)nv + 1) * sizeof(int));
   s->clearBuf = (int*)malloc(((size_t)nv + 1) * sizeof(int));
   s->lvlMark = (int*)calloc(2 * (size_t)nv + 4, sizeof(int));
   return s;
}

static void *lqsPoolAlloc(LqSolver *s, size_t bytes) {
   bytes = (bytes + 7) & ~(size_t)7;
   if (s->poolLeft < bytes) {
      size_t sz = bytes > ((size_t)1 << 20) ? bytes : ((size_t)1 << 20);
      if (s->nChunks == s->capChunks) { s->capChunks = s->capChunks ? 2 * s->capChunks : 16; s->chunks = (char**)realloc(s->chunks, s->capChunks * sizeof(char*)); }
      char *p = (char*)malloc(sz);
      s->chunks[s->nChunks++] = p; s->poolCur = p; s->poolLeft = sz;
   }
   void *r = s->poolCur; s->poolCur += bytes; s->poolLeft -= bytes;
   return r;
}

static void lqsFree(LqSolver *s) {
   if (!s) return;
   for (int i = 0; i < s->nChunks; i++) free(s->chunks[i]);     /* problem clauses live in the arena */
   free(s->chunks);
   for (int i = 0; i < s->nLrn; i++) free(s->lrn[i]);
   for (int i = 0; i < 2 * s->nv + 2; i++) free(s->watches[i].a);
   free(s->watches); free(s->assigns); free(s->level); free(s->reason); free(s->phase);
   free(s->seen); free(s->act); free(s->heap); free(s->heapPos); free(s->trail); free(s->lim);
   free(s->cls); free(s->lrn); free(s->learntBuf); free(s->clearBuf); free(s->lvlMark);
   free(s);
}

static inline void lqsWatch(LqSolver *s, int lit, LqClause *c, int blocker) {
   LqWList *w = &s->watches[lit];
   if (w->n == w->cap) { w->cap = w->cap ? 2 * w->cap : 4; w->a = (LqWatch*)realloc(w->a, w->cap * sizeof(LqWatch)); }
   w->a[w->n].c = c; w->a[w->n].blocker = blocker; w->n++;
}

static inline void lqsEnqueue(LqSolver *s, int l, LqClause *from) {
   int v = l >> 1;
   s->assigns[v] = (l & 1) ? -1 : 1;
   s->level[v] = s->nLim;
   s->reason[v] = from;
   s->trail[s->trailN++] = l;
}

static LqClause *lqsPropagate(LqSolver *s) {
   LqClause *confl = NULL;
   while (s->qhead < s->trailN) {
      int p = s->trail[s->qhead++];
      int fl = p ^ 1;                       /* literal that just became false */
      LqWList *ws = &s->watches[fl];
      int i = 0, j = 0;
      while (i < ws->n) {
         LqWatch w = ws->a[i++];
         if (lqsVal(s, w.blocker) == 1) { ws->a[j++] = w; continue; }
         LqClause *c = w.c;
         if (c->lits[0] == fl) { c->lits[0] = c->lits[1]; c->lits[1] = fl; }
         int first = c->lits[0];
         LqWatch nw = { c, first };
         if (first != w.blocker && lqsVal(s, first) == 1) { ws->a[j++] = nw; continue; }
         int found = 0;
         for (int k = 2; k < c->size; k++) {
            if (lqsVal(s, c->lits[k]) != -1) {
               c->lits[1] = c->lits[k]; c->lits[k] = fl;
               lqsWatch(s, c->lits[1], c, first);
               found = 1; break;
            }
         }
         if (found) continue;
         ws->a[j++] = nw;
         if (lqsVal(s, first) == -1) {
            confl = c;
            s->qhead = s->trailN;
            while (i < ws->n) ws->a[j++] = ws->a[i++];
         } else lqsEnqueue(s, first, c);
      }
      ws->n = j;
      if (confl) return confl;
   }
   return NULL;
}

static void lqsCancelUntil(LqSolver *s, int lvl) {
   if (s->nLim <= lvl) return;
   for (int i = s->trailN - 1; i >= s->lim[lvl]; i--) {
      int v = s->trail[i] >> 1;
      s->phase[v] = s->assigns[v];
      s->assigns[v] = 0; s->reason[v] = NULL;
      lqsHeapInsert(s, v);
   }
   s->trailN = s->lim[lvl]; s->qhead = s->trailN; s->nLim = lvl;
}

/* Add a clause given with DIMACS literals.  Returns 0 if the formula became trivially UNSAT. */
static int lqsAddClause(LqSolver *s, const int *dim, int n) {
   if (!s->ok) return 0;
   int tmpStack[65];                                  /* clauses of the encoder have at most 64 literals */
   int *tmp = n <= 64 ? tmpStack : (int*)malloc((n + 1) * sizeof(int));
   int m = 0;
   for (int i = 0; i < n; i++) {
      int l = dim[i] > 0 ? 2 * (dim[i] - 1) : 2 * (-dim[i] - 1) + 1;
      int skip = 0;
      if (lqsVal(s, l) == 1) skip = 1;            /* satisfied at level 0 */
      for (int k = 0; k < m && !skip; k++) { if (tmp[k] == l) { skip = -1; break; } if (tmp[k] == (l ^ 1)) { skip = 1; break; } }
      if (skip == 1) { if (tmp != tmpStack) free(tmp); return 1; }
      if (skip == -1) continue;                    /* duplicate */
      if (lqsVal(s, l) == -1) continue;            /* false at level 0 */
      tmp[m++] = l;
   }
   if (m == 0) { s->ok = 0; if (tmp != tmpStack) free(tmp); return 0; }
   if (m == 1) {
      lqsEnqueue(s, tmp[0], NULL);
      if (lqsPropagate(s)) s->ok = 0;
      if (tmp != tmpStack) free(tmp);
      return s->ok;
   }
   LqClause *c = (LqClause*)lqsPoolAlloc(s, sizeof(LqClause) + m * sizeof(int));
   c->size = m; c->lbd = 0; c->learnt = 0; c->act = 0;
   memcpy(c->lits, tmp, m * sizeof(int));
   if (tmp != tmpStack) free(tmp);
   if (s->nCls == s->capCls) { s->capCls = s->capCls ? 2 * s->capCls : 256; s->cls = (LqClause**)realloc(s->cls, s->capCls * sizeof(LqClause*)); }
   s->cls[s->nCls++] = c;
   lqsWatch(s, c->lits[0], c, c->lits[1]);
   lqsWatch(s, c->lits[1], c, c->lits[0]);
   return 1;
}

/* A copy of a solver that has not been solved with yet (no learned clauses): the problem clauses go into one
** block and the watch lists are allocated at their final size, so cloning needs a handful of allocations instead
** of one per clause.  Used to give every thread its own copy of a template that was built once. */
static LqSolver *lqsClone(const LqSolver *m) {
   LqSolver *s = lqsNew(m->nv);
   s->ok = m->ok;
   memcpy(s->assigns, m->assigns, (size_t)m->nv + 1);
   memcpy(s->level, m->level, ((size_t)m->nv + 1) * sizeof(int));
   memcpy(s->trail, m->trail, (size_t)m->trailN * sizeof(int));
   s->trailN = m->trailN; s->qhead = m->qhead;
   memcpy(s->phase, m->phase, (size_t)m->nv + 1);
   int *cnt = (int*)calloc(2 * (size_t)m->nv + 2, sizeof(int));
   size_t bytes = 0;
   for (int i = 0; i < m->nCls; i++) {
      const LqClause *c = m->cls[i];
      cnt[c->lits[0]]++; cnt[c->lits[1]]++;
      bytes += (sizeof(LqClause) + (size_t)c->size * sizeof(int) + 7) & ~(size_t)7;
   }
   for (int l = 0; l < 2 * m->nv; l++)
      if (cnt[l]) { s->watches[l].cap = cnt[l] + 4; s->watches[l].a = (LqWatch*)malloc((size_t)s->watches[l].cap * sizeof(LqWatch)); }
   if (bytes) {
      s->chunks = (char**)malloc(sizeof(char*)); s->capChunks = 1;
      s->chunks[0] = (char*)malloc(bytes); s->nChunks = 1; s->poolCur = s->chunks[0]; s->poolLeft = bytes;
   }
   s->cls = (LqClause**)malloc(((size_t)m->nCls + 1) * sizeof(LqClause*)); s->capCls = m->nCls + 1;
   for (int i = 0; i < m->nCls; i++) {
      const LqClause *c = m->cls[i];
      LqClause *d = (LqClause*)lqsPoolAlloc(s, sizeof(LqClause) + (size_t)c->size * sizeof(int));
      memcpy(d, c, sizeof(LqClause) + (size_t)c->size * sizeof(int));
      s->cls[s->nCls++] = d;
      lqsWatch(s, d->lits[0], d, d->lits[1]);
      lqsWatch(s, d->lits[1], d, d->lits[0]);
   }
   free(cnt);
   return s;
}

static inline void lqsVarBump(LqSolver *s, int v) {
   if ((s->act[v] += s->varInc) > 1e100) {
      for (int i = 0; i < s->nv; i++) s->act[i] *= 1e-100;
      s->varInc *= 1e-100;
   }
   if (s->heapPos[v] >= 0) lqsHeapUp(s, s->heapPos[v]);
}
static inline void lqsClaBump(LqSolver *s, LqClause *c) {
   if ((c->act += (float)s->claInc) > 1e20f) {
      for (int i = 0; i < s->nLrn; i++) s->lrn[i]->act *= 1e-20f;
      s->claInc *= 1e-20;
   }
}

/* 1UIP conflict analysis.  Result in s->learntBuf[0..*n), asserting literal first. */
static void lqsAnalyze(LqSolver *s, LqClause *confl, int *n, int *bt) {
   int *learnt = s->learntBuf, nl = 1, pathC = 0, p = -1, idx = s->trailN - 1, nclear = 0;
   learnt[0] = 0;
   do {
      if (confl->learnt) lqsClaBump(s, confl);
      for (int j = (p == -1 ? 0 : 1); j < confl->size; j++) {
         int q = confl->lits[j], v = q >> 1;
         if (!s->seen[v] && s->level[v] > 0) {
            lqsVarBump(s, v);
            s->seen[v] = 1; s->clearBuf[nclear++] = v;
            if (s->level[v] >= s->nLim) pathC++; else learnt[nl++] = q;
         }
      }
      while (!s->seen[s->trail[idx--] >> 1]) ;
      p = s->trail[idx + 1];
      confl = s->reason[p >> 1];
      s->seen[p >> 1] = 0;
      pathC--;
   } while (pathC > 0);
   learnt[0] = p ^ 1;
   /* local clause minimisation */
   int j = 1;
   for (int i = 1; i < nl; i++) {
      LqClause *r = s->reason[learnt[i] >> 1];
      int keep = 1;
      if (r) {
         keep = 0;
         for (int k = 1; k < r->size; k++) {
            int u = r->lits[k] >> 1;
            if (!s->seen[u] && s->level[u] > 0) { keep = 1; break; }
         }
      }
      if (keep) learnt[j++] = learnt[i];
   }
   nl = j;
   for (int i = 0; i < nclear; i++) s->seen[s->clearBuf[i]] = 0;
   int b = 0;
   if (nl > 1) {
      int mi = 1;
      for (int i = 2; i < nl; i++) if (s->level[learnt[i] >> 1] > s->level[learnt[mi] >> 1]) mi = i;
      int t = learnt[1]; learnt[1] = learnt[mi]; learnt[mi] = t;
      b = s->level[learnt[1] >> 1];
   }
   *n = nl; *bt = b;
}

static int lqsCmpAct(const void *a, const void *b) {
   float x = (*(LqClause* const*)a)->act, y = (*(LqClause* const*)b)->act;
   return (x > y) - (x < y);
}
static void lqsReduceDB(LqSolver *s) {
   int cand = 0;
   LqClause **tmp = (LqClause**)malloc((s->nLrn + 1) * sizeof(LqClause*));
   for (int i = 0; i < s->nLrn; i++) if (s->lrn[i]->lbd > 2 && s->lrn[i]->size > 2) tmp[cand++] = s->lrn[i];
   qsort(tmp, cand, sizeof(LqClause*), lqsCmpAct);
   for (int i = 0; i < cand / 2; i++) {
      LqClause *c = tmp[i];
      int v = c->lits[0] >> 1;
      if (s->reason[v] == c && lqsVal(s, c->lits[0]) == 1) continue;   /* locked */
      c->learnt = 2;                                                    /* mark deleted */
   }
   free(tmp);
   for (int l = 0; l < 2 * s->nv; l++) {
      LqWList *w = &s->watches[l]; int j = 0;
      for (int i = 0; i < w->n; i++) if (w->a[i].c->learnt != 2) w->a[j++] = w->a[i];
      w->n = j;
   }
   int j = 0;
   for (int i = 0; i < s->nLrn; i++) { if (s->lrn[i]->learnt == 2) free(s->lrn[i]); else s->lrn[j++] = s->lrn[i]; }
   s->nLrn = j;
}

static double lqsNow(void) {
   struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec + 1e-9 * ts.tv_nsec;
}
static long lqsLuby(int x) {
   int size, seq;
   for (size = 1, seq = 0; size < x + 1; seq++, size = 2 * size + 1) ;
   while (size - 1 != x) { size = (size - 1) >> 1; seq--; x = x % size; }
   return 1L << seq;
}

/* Propagation-only test: do the assumptions (internal literals) conflict with the clause database,
** learned clauses included, by unit propagation alone?  Returns 1 if refuted. */
static int lqsPropCheck(LqSolver *s, const int *assump, int na) {
   lqsCancelUntil(s, 0);
   if (!s->ok) return 1;
   if (lqsPropagate(s)) { s->ok = 0; return 1; }
   for (int i = 0; i < na; i++) {
      int p = assump[i], v = lqsVal(s, p);
      if (v == 1) continue;
      if (v == -1) { lqsCancelUntil(s, 0); return 1; }
      if (s->nLim == s->limCap) { s->limCap *= 2; s->lim = (int*)realloc(s->lim, s->limCap * sizeof(int)); }
      s->lim[s->nLim++] = s->trailN;
      lqsEnqueue(s, p, NULL);
      if (lqsPropagate(s)) { lqsCancelUntil(s, 0); return 1; }
   }
   lqsCancelUntil(s, 0);
   return 0;
}

/* Solve under assumptions.  Returns 1 = SAT (model in s->assigns until the next call), 0 = UNSAT under the
** assumptions, -1 = gave up (conflict or time limit).  Learned clauses are kept between calls. */
static int lqsSolveA(LqSolver *s, const int *assump, int na, long confLimit, double secLimit) {
   lqsCancelUntil(s, 0);
   if (!s->ok) return 0;
   if (lqsPropagate(s)) { s->ok = 0; return 0; }
   double t0 = secLimit > 0 ? lqsNow() : 0;
   long start = s->conflicts;
   if (!s->maxLrn) s->maxLrn = s->nCls / 3 + 2000;
   int restartIdx = 0;
   for (;;) {
      long budget = 64 * lqsLuby(restartIdx++), cfl = 0;
      for (;;) {
         LqClause *confl = lqsPropagate(s);
         if (confl) {
            s->conflicts++; cfl++;
            if (s->nLim == 0) { s->ok = 0; return 0; }
            int n, bt;
            lqsAnalyze(s, confl, &n, &bt);
            lqsCancelUntil(s, bt);
            if (n == 1) lqsEnqueue(s, s->learntBuf[0], NULL);
            else {
               LqClause *c = (LqClause*)malloc(sizeof(LqClause) + n * sizeof(int));
               c->size = n; c->learnt = 1; c->act = 0;
               memcpy(c->lits, s->learntBuf, n * sizeof(int));
               int nl = 0;                                   /* LBD: number of distinct decision levels */
               ++s->markGen;
               for (int i = 0; i < n; i++) {
                  int lv = s->level[c->lits[i] >> 1];
                  if (s->lvlMark[lv] != s->markGen) { s->lvlMark[lv] = s->markGen; nl++; }
               }
               c->lbd = nl;
               if (s->nLrn == s->capLrn) { s->capLrn = s->capLrn ? 2 * s->capLrn : 256; s->lrn = (LqClause**)realloc(s->lrn, s->capLrn * sizeof(LqClause*)); }
               s->lrn[s->nLrn++] = c;
               lqsWatch(s, c->lits[0], c, c->lits[1]);
               lqsWatch(s, c->lits[1], c, c->lits[0]);
               lqsClaBump(s, c);
               lqsEnqueue(s, c->lits[0], c);
            }
            s->varInc *= 1.0 / 0.95; s->claInc *= 1.0 / 0.999;
            if ((s->conflicts & 255) == 0 && secLimit > 0 && lqsNow() - t0 > secLimit) { lqsCancelUntil(s, 0); return -1; }
         } else {
            if (confLimit >= 0 && s->conflicts - start >= confLimit) { lqsCancelUntil(s, 0); return -1; }
            if (cfl >= budget) { lqsCancelUntil(s, 0); break; }
            if (s->nLrn - s->trailN >= s->maxLrn) { lqsReduceDB(s); s->maxLrn += s->maxLrn / 20; }
            int next = -1;
            while (s->nLim < na) {                            /* assumptions are decided first, one level each */
               int p = assump[s->nLim], pv = lqsVal(s, p);
               if (pv == 1) {
                  if (s->nLim == s->limCap) { s->limCap *= 2; s->lim = (int*)realloc(s->lim, s->limCap * sizeof(int)); }
                  s->lim[s->nLim++] = s->trailN;              /* already true: dummy level */
               } else if (pv == -1) { lqsCancelUntil(s, 0); return 0; }
               else { next = p; break; }
            }
            if (next < 0) {
               int v = -1;
               while (s->heapN > 0) { int c = lqsHeapPop(s); if (s->assigns[c] == 0) { v = c; break; } }
               if (v < 0) return 1;
               next = 2 * v + (s->phase[v] == 1 ? 0 : 1);
            }
            if (s->nLim == s->limCap) { s->limCap *= 2; s->lim = (int*)realloc(s->lim, s->limCap * sizeof(int)); }
            s->lim[s->nLim++] = s->trailN;
            lqsEnqueue(s, next, NULL);
         }
      }
   }
}
static int lqsSolve(LqSolver *s, long confLimit, double secLimit) { return lqsSolveA(s, NULL, 0, confLimit, secLimit); }
/* ---- CNF and clause templates ---- */
typedef struct { int *lits; size_t n, cap; long ncl; int nvars; int unsat; int condVar[MAXCONDS]; } LqCnf;
static void lqCnfInit(LqCnf *c) { memset(c, 0, sizeof *c); c->nvars = 1; }
static void lqCnfFree(LqCnf *c) { free(c->lits); c->lits = NULL; }
static inline int lqNewVar(LqCnf *c) { return ++c->nvars; }
static inline void lqPush(LqCnf *c, int l) {
   if (c->n == c->cap) { c->cap = c->cap ? 2 * c->cap : 8192; c->lits = (int*)realloc(c->lits, c->cap * sizeof(int)); if (!c->lits) { fprintf(stderr, "Error: out of memory (SAT)\n"); exit(1); } }
   c->lits[c->n++] = l;
}
/* add a clause, simplifying constants, duplicates and tautologies */
static void lqEmit(LqCnf *c, const int *lits, int n) {
   int tmp[48], m = 0;
   for (int i = 0; i < n; i++) {
      int l = lits[i];
      if (l == 1) return;
      if (l == -1) continue;
      int dup = 0;
      for (int k = 0; k < m; k++) { if (tmp[k] == -l) return; if (tmp[k] == l) { dup = 1; break; } }
      if (!dup && m < 48) tmp[m++] = l;
   }
   if (m == 0) { c->unsat = 1; return; }
   for (int i = 0; i < m; i++) lqPush(c, tmp[i]);
   lqPush(c, 0);
   c->ncl++;
}
static inline int lqCond(LqCnf *c, int k) { if (!c->condVar[k]) c->condVar[k] = lqNewVar(c); return c->condVar[k]; }

/* ---- prime implicants (Quine-McCluskey) over nv <= 9 variables ----
** Returns the prime implicants of ON u DC that cover at least one ON minterm. */
static int lqQM(int nv, const uint8_t *on, const uint8_t *dc, unsigned short *om, unsigned short *ov, int cap) {
   int npts = 1 << nv, full = npts - 1, cmax = 1, nout = 0;
   for (int i = 0; i < nv; i++) cmax *= 3;
   size_t tab = (size_t)npts * npts;
   unsigned short *cm = (unsigned short*)malloc(cmax * sizeof(short)), *cv = (unsigned short*)malloc(cmax * sizeof(short));
   unsigned short *xm = (unsigned short*)malloc(cmax * sizeof(short)), *xv = (unsigned short*)malloc(cmax * sizeof(short));
   int *sc = (int*)calloc(tab, sizeof(int)), *sx = (int*)calloc(tab, sizeof(int));
   unsigned char *merged = (unsigned char*)malloc(cmax);
   int cn = 0;
   for (int m = 0; m < npts; m++) if (on[m] || dc[m]) { cm[cn] = (unsigned short)full; cv[cn] = (unsigned short)m; sc[(size_t)full * npts + m] = cn + 1; cn++; }
   while (cn > 0) {
      int xn = 0;
      memset(merged, 0, cn);
      memset(sx, 0, tab * sizeof(int));
      for (int i = 0; i < cn; i++)
         for (int b = 0; b < nv; b++) {
            if (!(cm[i] & (1 << b))) continue;
            int pv = cv[i] ^ (1 << b);
            int pi = sc[(size_t)cm[i] * npts + pv];
            if (!pi) continue;
            merged[i] = 1; merged[pi - 1] = 1;
            unsigned short nmk = (unsigned short)(cm[i] & ~(1 << b)), nvl = (unsigned short)(cv[i] & ~(1 << b));
            if (!sx[(size_t)nmk * npts + nvl]) { xm[xn] = nmk; xv[xn] = nvl; sx[(size_t)nmk * npts + nvl] = xn + 1; xn++; }
         }
      for (int i = 0; i < cn; i++) {
         if (merged[i]) continue;
         int cov = 0;
         for (int m = 0; m < npts; m++) if (on[m] && (m & cm[i]) == cv[i]) { cov = 1; break; }
         if (cov && nout < cap) { om[nout] = cm[i]; ov[nout] = cv[i]; nout++; }
      }
      { unsigned short *t; t = cm; cm = xm; xm = t; t = cv; cv = xv; xv = t; int *ti = sc; sc = sx; sx = ti; }
      cn = xn;
   }
   free(cm); free(cv); free(xm); free(xv); free(sc); free(sx); free(merged);
   return nout;
}

/* ---- clause templates for one cell: neighbourhood signature -> implicants ---- */
enum { LQ_T0 = 0, LQ_T1 = 1, LQ_TF = 2, LQ_TC = 3 };
typedef struct { unsigned short mask, val; unsigned char kind, cond; } LqImpl;
typedef struct { uint64_t key; int nv, n; LqImpl *imp; } LqTmpl;
static _Thread_local LqTmpl **lqTH;
static _Thread_local size_t lqTHcap, lqTHcount;
long lqTemplatesBuilt;


/* Optional: replace the set of ALL prime implicants by a greedy minimal cover of the on-set.  The constraint is
** the same, but unit propagation is weaker (a smaller clause set is no longer arc consistent per cell). */
static int lqCoverMode = -1;
static int lqMaybeCover(int nv, const uint8_t *on, unsigned short *om, unsigned short *ov, int n) {
   if (lqCoverMode < 0) lqCoverMode = getenv("LQ_COVER") ? atoi(getenv("LQ_COVER")) : 0;
   if (!lqCoverMode || n <= 1) return n;
   int npts = 1 << nv;
   uint8_t uncovered[512]; int left = 0;
   for (int m = 0; m < npts; m++) { uncovered[m] = on[m]; left += on[m]; }
   uint8_t used[4096]; memset(used, 0, sizeof used);
   int out = 0;
   unsigned short *rm = (unsigned short*)malloc(n * sizeof(short)), *rv = (unsigned short*)malloc(n * sizeof(short));
   while (left > 0) {
      int best = -1, bestc = 0;
      for (int i = 0; i < n; i++) {
         if (used[i]) continue;
         int cnt = 0;
         for (int m = 0; m < npts; m++) if (uncovered[m] && (m & om[i]) == ov[i]) cnt++;
         if (cnt > bestc) { bestc = cnt; best = i; }
      }
      if (best < 0) break;
      used[best] = 1; rm[out] = om[best]; rv[out] = ov[best]; out++;
      for (int m = 0; m < npts; m++) if (uncovered[m] && (m & om[best]) == ov[best]) { uncovered[m] = 0; left--; }
   }
   memcpy(om, rm, out * sizeof(short)); memcpy(ov, rv, out * sizeof(short));
   free(rm); free(rv);
   return out;
}

static LqTmpl *lqBuildTemplate(uint64_t key, const int *code, int nv) {
   int npts = 1 << nv;
   int val[512];
   for (int m = 0; m < npts; m++) {
      int idx = 0;
      for (int i = 0; i < 9; i++) {
         int bit;
         if (code[i] < 2) bit = code[i];
         else bit = ((m >> ((code[i] - 2) >> 1)) & 1) ^ ((code[i] - 2) & 1);
         idx |= bit << i;
      }
      val[m] = ruleTable3x3[idx];
   }
   uint8_t on[512], dc[512];
   unsigned short om[4096], ov[4096];
   LqImpl *imp = NULL; int n = 0, capI = 0;
   #define LQ_ADD(kindv, condv, cnt) for (int q_ = 0; q_ < (cnt); q_++) { \
         if (n == capI) { capI = capI ? 2 * capI : 64; imp = (LqImpl*)realloc(imp, capI * sizeof(LqImpl)); } \
         imp[n].mask = om[q_]; imp[n].val = ov[q_]; imp[n].kind = (unsigned char)(kindv); imp[n].cond = (unsigned char)(condv); n++; }
   for (int m = 0; m < npts; m++) { on[m] = (val[m] == 0); dc[m] = (val[m] == -1); }
   LQ_ADD(LQ_T0, 0, lqMaybeCover(nv, on, om, ov, lqQM(nv, on, dc, om, ov, 4096)))
   for (int m = 0; m < npts; m++) { on[m] = (val[m] == 1); dc[m] = (val[m] == -1); }
   LQ_ADD(LQ_T1, 0, lqMaybeCover(nv, on, om, ov, lqQM(nv, on, dc, om, ov, 4096)))
   for (int m = 0; m < npts; m++) { on[m] = (val[m] == -1); dc[m] = 0; }
   LQ_ADD(LQ_TF, 0, lqMaybeCover(nv, on, om, ov, lqQM(nv, on, dc, om, ov, 4096)))
   if (rsMode) {
      for (int c = 0; c < rsK; c++) {
         int any = 0;
         for (int m = 0; m < npts; m++) { on[m] = (val[m] == 2 + c); dc[m] = (val[m] == -1); any |= on[m]; }
         if (any) LQ_ADD(LQ_TC, c, lqMaybeCover(nv, on, om, ov, lqQM(nv, on, dc, om, ov, 4096)))
      }
   }
   #undef LQ_ADD
   LqTmpl *t = (LqTmpl*)malloc(sizeof(LqTmpl));
   t->key = key; t->nv = nv; t->n = n; t->imp = imp;
   __atomic_fetch_add(&lqTemplatesBuilt, 1, __ATOMIC_RELAXED);
   return t;
}

static LqTmpl *lqTemplate(const int *code, int nv) {
   uint64_t key = 0;
   for (int i = 8; i >= 0; i--) key = key * 20 + (uint64_t)code[i];
   if (lqTHcount * 2 >= lqTHcap) {
      size_t nc = lqTHcap ? 2 * lqTHcap : 1024;
      LqTmpl **nh = (LqTmpl**)calloc(nc, sizeof(LqTmpl*));
      for (size_t i = 0; i < lqTHcap; i++) if (lqTH[i]) { size_t j = (lqTH[i]->key * 0x9E3779B97F4A7C15ULL >> 20) & (nc - 1); while (nh[j]) j = (j + 1) & (nc - 1); nh[j] = lqTH[i]; }
      free(lqTH); lqTH = nh; lqTHcap = nc;
   }
   size_t j = (key * 0x9E3779B97F4A7C15ULL >> 20) & (lqTHcap - 1);
   while (lqTH[j]) { if (lqTH[j]->key == key) return lqTH[j]; j = (j + 1) & (lqTHcap - 1); }
   LqTmpl *t = lqBuildTemplate(key, code, nv);
   lqTH[j] = t; lqTHcount++;
   return t;
}

/* The rule constraint of one cell: lit[i] is the literal of bit i of the rule-table index
** (bits 6..8: row above, 3..5: the cell's own row, 0..2: row below, each from the left),
** res the literal of the new state of the cell. */
static void lqAddCell(LqCnf *cnf, const int *lit, int res) {
   int code[9], vars[9], nv = 0;
   for (int i = 0; i < 9; i++) {
      int l = lit[i];
      if (l == 1) code[i] = 1;
      else if (l == -1) code[i] = 0;
      else {
         int v = l < 0 ? -l : l, k;
         for (k = 0; k < nv; k++) if (vars[k] == v) break;
         if (k == nv) vars[nv++] = v;
         code[i] = 2 + 2 * k + (l < 0 ? 1 : 0);
      }
   }
   LqTmpl *t = lqTemplate(code, nv);
   int cl[24];
   for (int q = 0; q < t->n; q++) {
      const LqImpl *im = &t->imp[q];
      int m = 0;
      for (int k = 0; k < nv; k++)
         if (im->mask & (1 << k)) cl[m++] = ((im->val >> k) & 1) ? -vars[k] : vars[k];
      switch (im->kind) {
         case LQ_T0: cl[m] = -res; lqEmit(cnf, cl, m + 1); break;
         case LQ_T1: cl[m] = res;  lqEmit(cnf, cl, m + 1); break;
         case LQ_TF: lqEmit(cnf, cl, m); break;
         default: {
            int x = lqCond(cnf, im->cond);
            cl[m] = -res; cl[m + 1] = x;  lqEmit(cnf, cl, m + 2);
            cl[m] = res;  cl[m + 1] = -x; lqEmit(cnf, cl, m + 2);
         }
      }
   }
}

/* at most k of the literals d[0..n) are true (sequential counter) */
static void lqAtMost(LqCnf *c, const int *d, int n, int k) {
   if (k >= n) return;
   if (k == 0) { for (int i = 0; i < n; i++) { int l = -d[i]; lqEmit(c, &l, 1); } return; }
   int *s = (int*)malloc((size_t)n * k * sizeof(int));
   for (int i = 0; i < n - 1; i++) for (int j = 0; j < k; j++) s[i * k + j] = lqNewVar(c);
   int cl[3];
   cl[0] = -d[0]; cl[1] = s[0]; lqEmit(c, cl, 2);
   for (int j = 1; j < k; j++) { cl[0] = -s[j]; lqEmit(c, cl, 1); }
   for (int i = 1; i < n - 1; i++) {
      cl[0] = -d[i]; cl[1] = s[i * k]; lqEmit(c, cl, 2);
      cl[0] = -s[(i - 1) * k]; cl[1] = s[i * k]; lqEmit(c, cl, 2);
      for (int j = 1; j < k; j++) {
         cl[0] = -d[i]; cl[1] = -s[(i - 1) * k + j - 1]; cl[2] = s[i * k + j]; lqEmit(c, cl, 3);
         cl[0] = -s[(i - 1) * k + j]; cl[1] = s[i * k + j]; lqEmit(c, cl, 2);
      }
      cl[0] = -d[i]; cl[1] = -s[(i - 1) * k + k - 1]; lqEmit(c, cl, 2);
   }
   cl[0] = -d[n - 1]; cl[1] = -s[(n - 2) * k + k - 1]; lqEmit(c, cl, 2);
   free(s);
}

/* ---- solving: built-in CDCL, or an external DIMACS solver (as LLS_SAT_solvers.py did) ---- */
/* ---- the unrolled strip ---- */
typedef struct {
   LqCnf cnf;
   int W, P, S, NR, ph0, zeroFrom, sym;
   int bnd;                       /* known rows 1..2P are variables (persistent template), to be fixed by assumptions */
   int colLo, freeInner;          /* only cells in columns >= colLo are constrained (outer strip); if freeInner the known rows' column colLo-1 is left free */
   row known[2 * MAXPERIOD + 2];
} LqJob;

static inline int lqCell(const LqJob *J, int q, int col) {
   if (q < J->S) {
      if (J->bnd) return 2 + J->NR * J->W + (q - 1) * J->W + col;
      if (J->freeInner && col == J->colLo - 1) return 2 + J->NR * J->W + q;
      return ((J->known[q] >> col) & 1) ? 1 : -1;
   }
   if (q - J->S >= J->zeroFrom) return -1;
   return 2 + (q - J->S) * J->W + col;
}
/* literal of a cell of row q at column col, which may lie outside 0..W-1 */
static inline int lqWin(const LqJob *J, int q, int col) {
   if (col >= J->W) return -1;
   if (col < 0) {
      if (J->sym == SYM_EVEN) return lqCell(J, q, 0);
      if (J->sym == SYM_ODD) return J->W > 1 ? lqCell(J, q, 1) : -1;
      return -1;
   }
   return lqCell(J, q, col);
}

static void lqConstraint(LqJob *J, int r1, int r2, int r3, int rt) {
   int lit[9], W = J->W;
   for (int j = J->colLo; j < W; j++) {
      for (int k = 0; k < 3; k++) {
         int col = j - 1 + k;
         lit[6 + k] = lqWin(J, r1, col);
         lit[3 + k] = lqWin(J, r2, col);
         lit[k]     = lqWin(J, r3, col);
      }
      lqAddCell(&J->cnf, lit, lqCell(J, rt, j));
   }
   /* cells outside the pattern must stay dead */
   for (int i = 0; i < 9; i++) lit[i] = -1;
   lit[6] = lqCell(J, r1, W - 1); lit[3] = lqCell(J, r2, W - 1); lit[0] = lqCell(J, r3, W - 1);
   lqAddCell(&J->cnf, lit, -1);
   if (J->sym == SYM_ASYM && J->colLo == 0) {
      for (int i = 0; i < 9; i++) lit[i] = -1;
      lit[8] = lqCell(J, r1, 0); lit[5] = lqCell(J, r2, 0); lit[2] = lqCell(J, r3, 0);
      lqAddCell(&J->cnf, lit, -1);
   }
   if (J->sym == SYM_GUTTER && J->colLo == 0) {
      for (int i = 0; i < 9; i++) lit[i] = -1;
      lit[6] = lit[0] = lqCell(J, r1, 0);
      lit[7] = lit[1] = lqCell(J, r2, 0);
      lit[8] = lit[2] = lqCell(J, r3, 0);
      lqAddCell(&J->cnf, lit, -1);
   }
}

/* Build the CNF for the NR rows after queue node theNode.  Rows with relative index
** >= zeroFrom are forced to be empty (used for closing a ship). */
/* ---- persistent solvers ---- */
typedef struct LqPersS { LqSolver *s; int NR, ph0, nvars; int condVar[MAXCONDS]; long lastUse; } LqPers;
static _Thread_local LqPers *lqPersTab[MAXPERIOD];
static int lqHorizon = 24;                      /* rows asked of the solver (--sat-horizon) */

static long lqBuiltTemplates, lqBuiltClauses, lqBuiltVars;
static LqPers *lqMaster[MAXPERIOD];            /* shared, never solved with: the source for per-thread clones */
static double lqStepMaster, lqMasterSecs;       /* serial time spent building master templates */
static long lqKeepPhases = 3;                   /* solvers a thread keeps (nodes of one deepening span at most 2-3 phases) */
static _Thread_local long lqUseClock;

/* build a template from scratch */
static LqPers *lqBuildPers(int ph0) {
   LqJob *J = (LqJob*)calloc(1, sizeof(LqJob));
   lqCnfInit(&J->cnf);
   J->W = width; J->P = period; J->S = 2 * period + 1; J->NR = lqHorizon; J->zeroFrom = lqHorizon + 1;
   J->sym = params[P_SYMMETRY]; J->ph0 = ph0; J->bnd = 1;
   J->cnf.nvars = 1 + J->NR * J->W + 2 * J->P * J->W;
   if (rsMode) for (int c = 0; c < rsK; c++) lqCond(&J->cnf, c);
   for (int a = J->S; a < J->S + J->NR; a++) {
      int ph = (J->ph0 + (a - J->S)) % period;
      lqConstraint(J, a - 2 * J->P, a - J->P, a, a - J->P + BACKOFF(ph));
   }
   if (rsMode && rsMaxChanges >= 0) {
      int d[MAXCONDS], nd = 0;
      for (int c = 0; c < rsK; c++) d[nd++] = rsCondBase[c] ? -J->cnf.condVar[c] : J->cnf.condVar[c];
      lqAtMost(&J->cnf, d, nd, rsMaxChanges);
   }
   LqPers *p = (LqPers*)calloc(1, sizeof(LqPers));
   p->NR = lqHorizon; p->ph0 = ph0; p->nvars = J->cnf.nvars;
   memcpy(p->condVar, J->cnf.condVar, sizeof p->condVar);
   p->s = lqsNew(J->cnf.nvars - 1);
   int cl[64], m = 0;
   if (J->cnf.unsat) p->s->ok = 0;
   for (size_t i = 0; i < J->cnf.n && p->s->ok; i++) {
      int l = J->cnf.lits[i];
      if (l == 0) { lqsAddClause(p->s, cl, m); m = 0; }
      else if (m < 64) cl[m++] = l > 0 ? l - 1 : l + 1;
   }
   __atomic_fetch_add(&lqBuiltTemplates, 1, __ATOMIC_RELAXED); __atomic_fetch_add(&lqBuiltClauses, J->cnf.ncl, __ATOMIC_RELAXED); __atomic_fetch_add(&lqBuiltVars, J->cnf.nvars, __ATOMIC_RELAXED);
   lqCnfFree(&J->cnf); free(J);
   return p;
}

static void lqPersFree(LqPers *p) { if (p) { lqsFree(p->s); free(p); } }

static LqPers *lqPersGet(int ph0) {
   LqPers *p = lqPersTab[ph0];
   if (p && p->NR == lqHorizon) { p->lastUse = ++lqUseClock; return p; }
   if (p) { lqPersFree(p); lqPersTab[ph0] = NULL; }
   LqPers *m = lqMaster[ph0];
   if (m && m->NR == lqHorizon) {                      /* clone the shared master: no per-clause allocation */
      p = (LqPers*)malloc(sizeof(LqPers));
      *p = *m;
      p->s = lqsClone(m->s);
   } else p = lqBuildPers(ph0);
   p->lastUse = ++lqUseClock;
   lqPersTab[ph0] = p;
   int active = 0;                                     /* keep only the most recently used phases */
   for (int i = 0; i < MAXPERIOD; i++) if (lqPersTab[i]) active++;
   while (active > lqKeepPhases) {
      int victim = -1;
      for (int i = 0; i < MAXPERIOD; i++)
         if (lqPersTab[i] && lqPersTab[i] != p && (victim < 0 || lqPersTab[i]->lastUse < lqPersTab[victim]->lastUse)) victim = i;
      if (victim < 0) break;
      lqPersFree(lqPersTab[victim]); lqPersTab[victim] = NULL; active--;
   }
   return p;
}

/* the assumption literals (internal encoding) describing queue node theNode; returns their number */
/* ---- pruning ---- */
static int  lqPrune = 0, lqHorizonFixed = 0, lqPruneStarted = 0;
static int  lqPruneVerbose = 0;                /* --sat-prune-verbose: full per-step report */
static int  lqPruneFactor = 2;                 /* horizon = factor * (deepening amount + 1), rounded up to a multiple of 16 */
static long lqPruneTrainK = 4;                 /* train on a dead node only if its depth-first search took >= K times an average training solve (0 = never) */
static long lqPruneConf = 5000;                /* conflict limit of a training solve */
static double lqGateFactor = 2.0;              /* test every node while  kill rate * avg DFS cost of killed nodes > factor * propagation cost  (0 = always) */
static int  lqGateOn = 1, lqCalibNow = 1, lqBadEvals = 0;
static struct { double sampN, sampKilled, sampKilledDfs, sampProp, sSN, sSKilled, sSKilledDfs, sSTime; } lqAcc;
static long lqSolveConf = 5000;                 /* --sat-prune-solve: conflict limit of the solve tried before the depth-first search (0 = never) */
static int  lqSolveOn = 0, lqSolveBad = 0;
static long lqStepNo;
static int  lqSampleMask = 15;               /* the main thread samples every (mask+1)th node */
static double lqWallTotal, lqCalibSpent;     /* elapsed deepening time, and what calibrating with the gate off has cost so far */
static int  lqPrevCalibOff;
static double lqTrainBuildPerNode;   /* seconds of training + template building per tested node, from steps where every node was tested */
typedef struct {
   long tested, killed, trained, trainDead, dfsNodes, sampN, sampKilled, cnt;
   long solveTried, solveKilled, sSN, sSKilled, sSTaken;
   double tProp, tTrain, tDfs, tBuild, sampProp, sampKilledDfs;
   double tSolve, sSTime, sSKilledDfs;
   double avgTrain;
   long histN[48], histWork[48];
} LqTL;
static _Thread_local LqTL lqTL;
static LqTL lqSum;                              /* merged over threads, since the start / of the last step */
static LqTL lqStep;                             /* merged over threads, this step only */
static double lqRegionWall, lqEstSaving, lqEstKillRate, lqEstKilledDfs, lqEstProp;
static _Thread_local int *lqAsBuf;
static _Thread_local int lqAsCap;

static void lqAddTL(LqTL *d, const LqTL *s) {
   d->tested += s->tested; d->killed += s->killed; d->trained += s->trained; d->trainDead += s->trainDead; d->dfsNodes += s->dfsNodes;
   d->sampN += s->sampN; d->sampKilled += s->sampKilled;
   d->solveTried += s->solveTried; d->solveKilled += s->solveKilled; d->sSN += s->sSN; d->sSKilled += s->sSKilled;
   d->tSolve += s->tSolve; d->sSTime += s->sSTime; d->sSKilledDfs += s->sSKilledDfs;
   d->tProp += s->tProp; d->tTrain += s->tTrain; d->tDfs += s->tDfs; d->tBuild += s->tBuild; d->sampProp += s->sampProp; d->sampKilledDfs += s->sampKilledDfs;
   for (int b = 0; b < 48; b++) { d->histN[b] += s->histN[b]; d->histWork[b] += s->histWork[b]; }
}
/* called once by every thread at the end of the parallel loop */
static void lqFlushTL(void) {
   pthread_mutex_lock(&lqStatsLock);
   {
      lqAddTL(&lqStep, &lqTL);
      lqAddTL(&lqSum, &lqTL);
      for (int b = 0; b < 48; b++) { lqHistN[b] += lqTL.histN[b]; lqHistWork[b] += lqTL.histWork[b]; }
   }
   pthread_mutex_unlock(&lqStatsLock);
   double avgTrain = lqTL.avgTrain, cnt = (double)lqTL.cnt;
   memset(&lqTL, 0, sizeof lqTL);
   lqTL.avgTrain = avgTrain; lqTL.cnt = (long)cnt;
}

static void lqPruneStep(int howDeep, const uint8_t *need) {          /* called once per deepening step, before the parallel loop */
   if (!lqPrune) return;
   if (!lqHorizonFixed) {
      if (!lqPruneStarted) { lqPruneStarted = 1; lqHorizon = 0; }
      int need = lqPruneFactor * (howDeep + 1);
      need = ((need + 15) / 16) * 16;
      if (need < 16) need = 16;
      /* never shrink, and grow geometrically: a template is expensive to build, and a longer horizon is always sound */
      if (need > lqHorizon) { int g = ((lqHorizon * 3 / 2 + 15) / 16) * 16; lqHorizon = need > g ? need : g; }
   }
   /* Decide whether propagation tests are worth their cost.  The evidence is accumulated over steps with a decay (a
   ** single step holds only a handful of kills and the cost of a node is heavy tailed, so one step can be badly
   ** wrong), and switching off needs two bad evaluations in a row: switching off wrongly is expensive, switching on
   ** wrongly costs one cheap step. */
   if (lqStep.tested >= 200) {                         /* what the training and the templates cost per node, not only the propagation */
      double cst = (lqStep.tTrain + lqStep.tBuild + lqStepMaster) / lqStep.tested;
      lqTrainBuildPerNode = lqTrainBuildPerNode == 0 ? cst : 0.5 * lqTrainBuildPerNode + 0.5 * cst;
   }
   if (lqStep.sampN + lqStep.sSN > 0) {               /* evidence only ages when new evidence arrives */
   lqAcc.sampN = lqAcc.sampN * 0.5 + lqStep.sampN;
   lqAcc.sampKilled = lqAcc.sampKilled * 0.5 + lqStep.sampKilled;
   lqAcc.sampKilledDfs = lqAcc.sampKilledDfs * 0.5 + lqStep.sampKilledDfs;
   lqAcc.sampProp = lqAcc.sampProp * 0.5 + lqStep.sampProp;
   lqAcc.sSN = lqAcc.sSN * 0.5 + lqStep.sSN;
   lqAcc.sSKilled = lqAcc.sSKilled * 0.5 + lqStep.sSKilled;
   lqAcc.sSKilledDfs = lqAcc.sSKilledDfs * 0.5 + lqStep.sSKilledDfs;
   lqAcc.sSTime = lqAcc.sSTime * 0.5 + lqStep.sSTime;
   }
   int propKnown = lqAcc.sampN >= 16, solveKnown = lqSolveConf > 0 && lqAcc.sSN >= 16, propWorth = 0, solveWorth = 0;
   if (propKnown) {
      lqEstKillRate = lqAcc.sampKilled / lqAcc.sampN;
      lqEstKilledDfs = lqAcc.sampKilled > 0 ? lqAcc.sampKilledDfs / lqAcc.sampKilled : 0;
      lqEstProp = lqAcc.sampProp / lqAcc.sampN;
      lqEstSaving = lqEstKillRate * lqEstKilledDfs - lqEstProp;
      propWorth = (lqEstKillRate * lqEstKilledDfs > lqGateFactor * (lqEstProp + lqTrainBuildPerNode));
   }
   if (solveKnown) {                                   /* the solve is tried on the nodes propagation did not refute */
      double ps = lqAcc.sSKilled / lqAcc.sSN, kd = lqAcc.sSKilled > 0 ? lqAcc.sSKilledDfs / lqAcc.sSKilled : 0, cs = lqAcc.sSTime / lqAcc.sSN;
      solveWorth = (ps * kd > lqGateFactor * (cs + lqTrainBuildPerNode));
      if (solveWorth) { lqSolveOn = 1; lqSolveBad = 0; }
      else if (lqSolveOn) { if (++lqSolveBad >= 2) { lqSolveOn = 0; lqSolveBad = 0; } }
   }
   if (propKnown || solveKnown) {
      /* tests (propagation, which is cheap) stay on while either stage pays; switching off needs two bad evaluations in a row */
      if (propWorth || (solveKnown && solveWorth)) { lqGateOn = 1; lqBadEvals = 0; }
      else if (lqGateOn) { if (++lqBadEvals >= 2) { lqGateOn = 0; lqBadEvals = 0; } }
   }
   if (lqGateFactor <= 0 && lqSolveConf > 0) lqSolveOn = 1;       /* --sat-prune-gate 0 forces every stage on (for verification) */
   double calibCostPrev = lqStep.sSTime + lqStep.sampProp + lqStep.tBuild;     /* what last step's calibration cost, before the statistics are cleared */
   memset(&lqStep, 0, sizeof lqStep);
   lqStepMaster = 0;
   lqStepNo++;
   /* tests stay on while the solve stage is on (it runs behind them) */
   if (lqSolveOn) { lqGateOn = 1; lqBadEvals = 0; }
   /* denser sampling until the solve stage has enough evidence (only ~1 sample in 5 reaches it) */
   lqSampleMask = (lqGateOn && lqSolveConf > 0 && lqAcc.sSN < 32) ? 3 : (lqGateOn ? 15 : 7);
   /* Calibrating while the gate is off costs something (a template on the main thread, a few solves): allow it only while
   ** its total stays below 1% of the elapsed deepening time.  Cheap steps calibrate rarely, steps of 100 s every time. */
   lqWallTotal += lqRegionWall;
   if (lqPrevCalibOff) lqCalibSpent += calibCostPrev;
   if (lqGateOn) lqCalibNow = 1;
   else lqCalibNow = (lqCalibSpent <= 0.01 * lqWallTotal);
   lqPrevCalibOff = (!lqGateOn && lqCalibNow);
   if (lqGateOn) {                                     /* every thread will test: build each needed template once, here */
      for (int ph = 0; ph < period; ph++) {
         if (!need[ph]) continue;
         if (lqMaster[ph] && lqMaster[ph]->NR == lqHorizon) continue;
         double t0 = lqsNow();
         lqPersFree(lqMaster[ph]); lqMaster[ph] = lqBuildPers(ph);
         lqStepMaster += lqsNow() - t0;
      }
      lqMasterSecs += lqStepMaster;
   }
}

/* the template is built lazily inside lqPersGet; its time is counted separately */
static int lqPrunePre(const uint16_t *known, int ph0, LqPers **pp, int *pna, double *propTime) {
   double tb = lqsNow();
   int existed = (lqPersTab[ph0] && lqPersTab[ph0]->NR == lqHorizon);
   LqPers *p = lqPersGet(ph0);
   double t0 = tb;                       /* looking up an existing solver takes nanoseconds: reuse the reading */
   if (!existed) { t0 = lqsNow(); lqTL.tBuild += t0 - tb; }
   int need = 2 * period * width + MAXCONDS + 8;
   if (lqAsCap < need) { lqAsBuf = (int*)realloc(lqAsBuf, need * sizeof(int)); lqAsCap = need; }
   int na = lqPersAssumeRows(p, known, lqAsBuf);
   int pr = lqsPropCheck(p->s, lqAsBuf, na);
   double dt = lqsNow() - t0;
   lqTL.tested++; if (pr) lqTL.killed++; lqTL.tProp += dt;
   *pp = p; *pna = na; *propTime = dt;
   return pr;
}
static void lqPruneTrain(LqPers *p, int na, double dfsTime) {
   if (!lqPruneTrainK) return;
   if (lqTL.avgTrain == 0) lqTL.avgTrain = 0.005;
   if (dfsTime < lqPruneTrainK * lqTL.avgTrain) return;
   double t0 = lqsNow();
   int r = lqsSolveA(p->s, lqAsBuf, na, lqPruneConf, 0);
   double dt = lqsNow() - t0;
   lqTL.trained++; if (r == 0) lqTL.trainDead++; lqTL.tTrain += dt;
   lqTL.avgTrain = lqTL.avgTrain * 0.9 + dt * 0.1;
}

/* --- verification (env LQ_CHECKKILL=1): a node refuted at horizon h has no chain of h rows, so a depth-first search with
** howDeep = h-1 must find it dead too; any node that search finds ALIVE would mean an unsound refutation --- */
static int lqSolvePreview(void);
static int lqGatePreview(void) {
   if (lqSolvePreview()) return 1;                      /* tests stay on while the solve stage is on */
   double n = lqAcc.sampN * 0.5 + lqStep.sampN, n2 = lqAcc.sSN * 0.5 + lqStep.sSN;
   int known = 0, worth = 0;
   if (n >= 16) {
      double k = lqAcc.sampKilled * 0.5 + lqStep.sampKilled, kd = lqAcc.sampKilledDfs * 0.5 + lqStep.sampKilledDfs, p = lqAcc.sampProp * 0.5 + lqStep.sampProp;
      known = 1; worth |= (k / n) * (k > 0 ? kd / k : 0) > lqGateFactor * (p / n + lqTrainBuildPerNode);
   }
   if (lqSolveConf > 0 && n2 >= 16) {
      double k = lqAcc.sSKilled * 0.5 + lqStep.sSKilled, kd = lqAcc.sSKilledDfs * 0.5 + lqStep.sSKilledDfs, t = lqAcc.sSTime * 0.5 + lqStep.sSTime;
      known = 1; worth |= (k / n2) * (k > 0 ? kd / k : 0) > lqGateFactor * (t / n2 + lqTrainBuildPerNode);
   }
   if (!known) return lqGateOn;
   if (worth) return 1;
   if (lqGateOn) return lqBadEvals + 1 < 2;
   return 0;
}
static int lqSolvePreview(void) {
   double n2 = lqAcc.sSN * 0.5 + lqStep.sSN;
   if (lqSolveConf <= 0) return 0;
   if (n2 < 16) return lqSolveOn;
   double k = lqAcc.sSKilled * 0.5 + lqStep.sSKilled, kd = lqAcc.sSKilledDfs * 0.5 + lqStep.sSKilledDfs, t = lqAcc.sSTime * 0.5 + lqStep.sSTime;
   if ((k / n2) * (k > 0 ? kd / k : 0) > lqGateFactor * (t / n2 + lqTrainBuildPerNode)) return 1;
   if (lqSolveOn) return lqSolveBad + 1 < 2;
   return 0;
}
static void lqPruneStepReport(void) {
   if (!lqPrune || !lqActive) return;
   int nthr = lqNumThreads;
   double ekd = lqStep.sampKilled ? lqStep.sampKilledDfs / lqStep.sampKilled : lqEstKilledDfs;
   double ekd2 = lqStep.sSKilled ? lqStep.sSKilledDfs / lqStep.sSKilled : (lqAcc.sSKilled > 0 ? lqAcc.sSKilledDfs / lqAcc.sSKilled : 0);
   double saved = lqStep.killed * ekd + lqStep.solveKilled * ekd2;
   double cost = lqStep.tProp + lqStep.tTrain + lqStep.tBuild + lqStepMaster + lqStep.tSolve;
   size_t l = strlen(lqStageMsg);
   if (!lqPruneVerbose) {
      /* one line per step, none when the step tested nothing */
      long refuted = lqStep.killed + lqStep.solveKilled;
      if (lqStep.tested || lqStep.trained) {
         snprintf(lqStageMsg + l, sizeof lqStageMsg - l, "%sSAT prune%s: %ld tested, %ld refuted (%.1f%%)",
            l ? "\n   " : "   ", lqGateOn ? "" : " (sampling)", lqStep.tested, refuted,
            lqStep.tested ? 100.0 * refuted / lqStep.tested : 0.0);
         l = strlen(lqStageMsg);
         if (lqStep.trained)
            snprintf(lqStageMsg + l, sizeof lqStageMsg - l, ", %ld training solves", lqStep.trained);
         l = strlen(lqStageMsg);
         snprintf(lqStageMsg + l, sizeof lqStageMsg - l, ", %.2f s", lqRegionWall);
      }
   }
   else snprintf(lqStageMsg + l, sizeof lqStageMsg - l,
      "%sSAT prune (horizon %d, tests %s, solve-first %s): %ld tested, %ld refuted by propagation (%.1f%%), %ld by a solve (of %ld tried), %ld training solves (%ld proved their node dead)\n"
      "      region wall %.2f s; thread-seconds: depth-first %.2f, propagation %.2f, solve-first %.2f, training %.2f, template builds/clones %.2f  (x%d threads); serial master builds %.2f s\n"
      "      calibration: propagation kill rate %.0f%% (killed nodes would have cost %.0f us, test %.0f us); solve refutes %.0f%% of the rest (%.0f us saved each, %.0f us per try); estimated saving %.1f thread-s vs SAT cost %.1f thread-s -> next step tests %s, solve-first %s",
      l ? "\n   " : "   ", lqHorizon, lqGateOn ? "on" : "sampled", lqSolveOn ? "on" : (lqSolveConf > 0 ? "off" : "disabled"),
      lqStep.tested, lqStep.killed, lqStep.tested ? 100.0 * lqStep.killed / lqStep.tested : 0.0, lqStep.solveKilled, lqStep.solveTried, lqStep.trained, lqStep.trainDead,
      lqRegionWall, lqStep.tDfs, lqStep.tProp, lqStep.tSolve, lqStep.tTrain, lqStep.tBuild, nthr, lqStepMaster,
      lqStep.sampN ? 100.0 * lqStep.sampKilled / lqStep.sampN : 0.0, 1e6 * ekd, lqStep.sampN ? 1e6 * lqStep.sampProp / lqStep.sampN : 0.0,
      lqStep.sSN ? 100.0 * lqStep.sSKilled / lqStep.sSN : 0.0, 1e6 * ekd2, lqStep.sSN ? 1e6 * lqStep.sSTime / lqStep.sSN : 0.0,
      saved, cost, lqGatePreview() ? "every node" : "calibration samples only", lqSolvePreview() ? "on" : "off");
   if (lqCheckKill) {
      l = strlen(lqStageMsg);
      snprintf(lqStageMsg + l, sizeof lqStageMsg - l, "%sCHECKKILL so far: %ld refuted nodes re-checked by depth-first search (%ld refuted by a solve), %ld violations", l ? "\n      " : "   ", lqCkN, lqCkSolveN, lqCkBad);
   }
}

/* ---- statistics and the deferred list ---- */

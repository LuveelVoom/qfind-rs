/* SAT pruning for qfind-rs: lqfind's --sat-prune (by Rhombic), lifted out of
** qfind-unified/src/common.h with its solver, clause templates, persistent
** per-(thread, phase) solvers and cost gate unchanged.  lq_body.inc is that code;
** this file supplies the globals it read from qfind and a small C API for Rust.
**
** Conventions at the boundary (same as qfind's C source):
**   table3x3[(r1 << 6) | (r2 << 3) | r3]: new state of the centre cell, r1 the
**     row two periods back (bits 6..8), r3 the newest row; bit k of each 3-bit
**     group is column (j - 1 + k); values 0, 1, or -1 (forbidden).
**   rows: bit j = column j, the 2P+1 rows ending at the queue node, oldest first.
**   ph0 = (phase of the queue node + 1) % period.
** Rulespace searches (lqfind's --range/-N) are not supported here.
*/
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#define MAXPERIOD 30
#define MAXWIDTH 14
#define MAXCONDS 1
#define SYM_UNDEF 0
#define SYM_ASYM 1
#define SYM_ODD 2
#define SYM_EVEN 3
#define SYM_GUTTER 4
#define P_SYMMETRY 0

static int width, period, lqNumThreads = 1;
static int params[1];
static int lqBackOff[MAXPERIOD];
#define BACKOFF(x) lqBackOff[x]
static int8_t ruleTable3x3[512];
static const int rsMode = 0, rsK = 0, rsMaxChanges = -1;
static const int rsCondBase[1] = {0};
static int lqActive = 1;
static char lqStageMsg[2048];
static long lqHistN[48], lqHistWork[48];
static pthread_mutex_t lqStatsLock = PTHREAD_MUTEX_INITIALIZER;
static int lqCheckKill = 0;
static long lqCkN, lqCkSolveN, lqCkBad;

typedef uint16_t row;
struct LqPersS;
static int lqPersAssumeRows(const struct LqPersS *p, const uint16_t *known, int *out);

#include "lq_body.inc"

/* the assumption literals (internal encoding) for the boundary rows known[1..2P] */
static int lqPersAssumeRows(const LqPers *p, const uint16_t *known, int *out) {
   int n = 0, P = period, W = width;
   for (int q = 1; q <= 2 * P; q++)
      for (int col = 0; col < W; col++) {
         int v = 2 + p->NR * W + (q - 1) * W + col;
         out[n++] = 2 * (v - 2) + (((known[q] >> col) & 1) ? 0 : 1);
      }
   return n;
}

/* ============================== API ============================== */

typedef struct {
   int width, period, sym, nthreads;
   const int8_t *table3x3;     /* 512 entries */
   const int *backoff;         /* period entries */
   int horizon;                /* 0 = scale with the deepening amount */
   int factor;
   long train_k, train_conf, solve_conf;
   double gate;
   int verbose;                /* --sat-prune-verbose */
} lqp_config;

typedef struct {
   LqPers *prs;
   int pna, prop_killed, sample, do_test, solve_tried, solve_killed;
   double prop_time, solve_time, t_dfs0;
} lqp_ctx;

void lqp_init(const lqp_config *c) {
   width = c->width; period = c->period; params[P_SYMMETRY] = c->sym; lqNumThreads = c->nthreads;
   memcpy(ruleTable3x3, c->table3x3, 512);
   for (int i = 0; i < c->period; i++) lqBackOff[i] = c->backoff[i];
   lqPrune = 1;
   if (c->horizon > 0) { lqHorizon = c->horizon; lqHorizonFixed = 1; }
   if (c->factor > 0) lqPruneFactor = c->factor;
   if (c->train_k >= 0) lqPruneTrainK = c->train_k;
   if (c->train_conf > 0) lqPruneConf = c->train_conf;
   if (c->solve_conf >= 0) lqSolveConf = c->solve_conf;
   if (c->gate >= 0) lqGateFactor = c->gate;
   lqPruneVerbose = c->verbose;
}

/* once per deepening step, before the per-node loop; need[ph0] = 1 for every ph0 present in the queue */
void lqp_step(int how_deep, const uint8_t *need) {
   lqPruneStep(how_deep, need);
}

/* Before the depth-first search of one node.  Returns 1 if the node is refuted and the
** depth-first search must be skipped (the caller kills the node), 0 to run it, then call lqp_post. */
int lqp_pre(lqp_ctx *x, int tid, const uint16_t *known, int ph0) {
   memset(x, 0, sizeof *x);
   if (tid == 0 && lqCalibNow && (++lqTL.cnt & lqSampleMask) == 0) { x->do_test = 1; x->sample = 1; }
   else if (lqGateOn || lqSolveOn) x->do_test = 1;
   if (x->do_test) x->prop_killed = lqPrunePre(known, ph0, &x->prs, &x->pna, &x->prop_time);
   if (x->do_test && !x->prop_killed && x->prs && lqSolveConf > 0 && (lqSolveOn || (x->sample && lqTL.sSTaken < 24))) {
      if (x->sample) lqTL.sSTaken++;
      double ts = lqsNow();
      int r = lqsSolveA(x->prs->s, lqAsBuf, x->pna, lqSolveConf, 0);
      x->solve_time = lqsNow() - ts; x->solve_tried = 1;
      lqTL.solveTried++; lqTL.tSolve += x->solve_time;
      if (r == 0) { x->solve_killed = 1; lqTL.solveKilled++; }
   }
   int refuted = x->prop_killed || x->solve_killed;
   if (refuted && !x->sample) return 1;
   x->t_dfs0 = lqsNow();
   return 0;
}

/* After the depth-first search (alive = it found an extension).  Returns 1 if the node must
** be killed anyway (a calibration sample that SAT refuted). */
int lqp_post(lqp_ctx *x, int alive) {
   double dfsTime = lqsNow() - x->t_dfs0;
   int refuted = x->prop_killed || x->solve_killed;
   lqTL.tDfs += dfsTime; lqTL.dfsNodes++;
   if (x->sample) {
      lqTL.sampN++; lqTL.sampProp += x->prop_time;
      if (x->prop_killed) { lqTL.sampKilled++; lqTL.sampKilledDfs += dfsTime; }
      if (x->solve_tried) {
         lqTL.sSN++; lqTL.sSTime += x->solve_time;
         if (x->solve_killed) { lqTL.sSKilled++; lqTL.sSKilledDfs += dfsTime; }
      }
   }
   if (!alive && !refuted && x->prs && !x->solve_tried) lqPruneTrain(x->prs, x->pna, dfsTime);
   return refuted;
}

/* every thread, at the end of the per-node loop */
void lqp_thread_flush(void) { lqFlushTL(); }

/* after the per-node loop; returns the step report (empty when there is nothing to say) */
const char *lqp_step_end(double region_wall) {
   lqRegionWall = region_wall;
   lqStageMsg[0] = 0;
   lqPruneStepReport();
   return lqStageMsg;
}

void lqp_final_report(void) {
   printf("\nSAT prune summary: %ld nodes tested, %ld refuted by propagation (%.1f%%), %ld by a solve (of %ld tried), %ld training solves (%ld proved dead)\n",
      lqSum.tested, lqSum.killed, lqSum.tested ? 100.0 * lqSum.killed / lqSum.tested : 0.0,
      lqSum.solveKilled, lqSum.solveTried, lqSum.trained, lqSum.trainDead);
   printf("  thread-seconds: depth-first %.2f, propagation %.2f, solve-first %.2f, training %.2f, template builds %.2f; serial master builds %.2f s\n",
      lqSum.tDfs, lqSum.tProp, lqSum.tSolve, lqSum.tTrain, lqSum.tBuild, lqMasterSecs);
   printf("  templates built: %ld (avg %ld clauses, %ld variables each)\n", lqBuiltTemplates,
      lqBuiltTemplates ? lqBuiltClauses / lqBuiltTemplates : 0, lqBuiltTemplates ? lqBuiltVars / lqBuiltTemplates : 0);
}

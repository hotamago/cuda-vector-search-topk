#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs_lib.h"

const char *vs_dist_name(vs_dist d) {
  return d == VS_DIST_GAUSS ? "gauss" : d == VS_DIST_CLUSTERED ? "clustered" : "ties";
}

static void usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s --impl NAME [options]\n"
          "  --n N  --d D  --b QUERIES  --k K      problem size (default 100000 128 16 10)\n"
          "  --dist gauss|clustered|ties --seed S  synthetic data\n"
          "  --base-fvecs F --query-fvecs F        real data; --n/--b cap the row counts\n"
          "  --warmup W --iters I                  timing (default 2 5)\n"
          "  --verify-queries Q                    queries to verify, 0 = off (default 8)\n"
          "  --eps E                               score tolerance override\n"
          "  --csv FILE                            append one result row\n"
          "  --list                                list implementations\n",
          prog);
}

int vs_parse_args(int argc, char **argv, vs_options *o) {
  static const struct option L[] = {
      {"impl", 1, 0, 'i'},   {"n", 1, 0, 'n'},           {"d", 1, 0, 'd'},
      {"b", 1, 0, 'b'},      {"k", 1, 0, 'k'},           {"dist", 1, 0, 'D'},
      {"seed", 1, 0, 's'},   {"warmup", 1, 0, 'w'},      {"iters", 1, 0, 't'},
      {"eps", 1, 0, 'e'},    {"verify-queries", 1, 0, 'v'}, {"csv", 1, 0, 'c'},
      {"base-fvecs", 1, 0, 'B'}, {"query-fvecs", 1, 0, 'Q'}, {"list", 0, 0, 'l'},
      {"help", 0, 0, 'h'},   {0, 0, 0, 0}};
  memset(o, 0, sizeof(*o));
  o->n = 100000;
  o->d = 128;
  o->b = 16;
  o->k = 10;
  o->seed = 42;
  o->warmup = 2;
  o->iters = 5;
  o->verify_queries = 8;
  o->eps = -1.0;
  int c;
  while ((c = getopt_long(argc, argv, "", L, NULL)) != -1) {
    switch (c) {
      case 'i': o->impl = optarg; break;
      case 'n': o->n = atoll(optarg); break;
      case 'd': o->d = atoi(optarg); break;
      case 'b': o->b = atoi(optarg); break;
      case 'k': o->k = atoi(optarg); break;
      case 's': o->seed = strtoull(optarg, NULL, 10); break;
      case 'w': o->warmup = atoi(optarg); break;
      case 't': o->iters = atoi(optarg); break;
      case 'e': o->eps = atof(optarg); break;
      case 'v': o->verify_queries = atoi(optarg); break;
      case 'c': o->csv = optarg; break;
      case 'B': o->base_fvecs = optarg; break;
      case 'Q': o->query_fvecs = optarg; break;
      case 'l': o->list = 1; break;
      case 'D':
        if (!strcmp(optarg, "gauss")) o->dist = VS_DIST_GAUSS;
        else if (!strcmp(optarg, "clustered")) o->dist = VS_DIST_CLUSTERED;
        else if (!strcmp(optarg, "ties")) o->dist = VS_DIST_TIES;
        else { fprintf(stderr, "unknown --dist %s\n", optarg); return 1; }
        break;
      default: usage(argv[0]); return 1;
    }
  }
  if (o->list) return 0;
  if (!o->impl) { usage(argv[0]); return 1; }
  if (!!o->base_fvecs != !!o->query_fvecs) {
    fprintf(stderr, "--base-fvecs and --query-fvecs must be given together\n");
    return 1;
  }
  if (o->n < 1 || o->n > INT32_MAX || o->d < 1 || o->b < 1 || o->b > 65535 || o->k < 1 ||
      o->k > VS_MAX_K || o->k > o->n || o->iters < 1 || o->warmup < 0 || o->verify_queries < 0) {
    fprintf(stderr, "invalid sizes: need 1<=k<=min(n,%d), 1<=b<=65535, n<=2^31-1\n", VS_MAX_K);
    return 1;
  }
  return 0;
}

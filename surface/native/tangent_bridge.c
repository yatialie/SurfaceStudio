/* Thin array adapter to the unmodified MikkTSpace reference implementation. */
#include "mikktspace.h"
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct { int count; const float *pos, *normal, *uv; float *out; } Arrays;
static Arrays *data(const SMikkTSpaceContext *ctx) { return (Arrays *)ctx->m_pUserData; }
static int faces(const SMikkTSpaceContext *ctx) { return data(ctx)->count; }
static int corners(const SMikkTSpaceContext *ctx,int f) { (void)ctx; (void)f; return 3; }
static void pos(const SMikkTSpaceContext *ctx,float *v,int f,int k) { memcpy(v,data(ctx)->pos+3*(3*f+k),3*sizeof(float)); }
static void normal(const SMikkTSpaceContext *ctx,float *v,int f,int k) { memcpy(v,data(ctx)->normal+3*(3*f+k),3*sizeof(float)); }
static void uv(const SMikkTSpaceContext *ctx,float *v,int f,int k) { memcpy(v,data(ctx)->uv+2*(3*f+k),2*sizeof(float)); }
static void tangent(const SMikkTSpaceContext *ctx,const float *v,float sign,int f,int k) {
    float *dest=data(ctx)->out+4*(3*f+k);
    memcpy(dest,v,3*sizeof(float)); dest[3]=sign;
}
API int surface_mikk(int count,const float *p,const float *n,const float *t,float *out) {
    SMikkTSpaceInterface callbacks={faces,corners,pos,normal,uv,tangent,0};
    Arrays arrays={count,p,n,t,out};
    SMikkTSpaceContext context={&callbacks,&arrays};
    return genTangSpaceDefault(&context);
}

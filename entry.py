"""Beat the slime mould: greedy corridor railway design.

Recipe: candidate nodes are the population peaks plus well-spread dense
cells. A peak-to-peak backbone (shortest paths in the candidate graph,
with a coverage bonus) is expanded along its frontier by the edges that
bring the most newly-covered people per km, until a coverage target set
from the city's density (share of people in cells over 2,000/km2).
Chord edges among network nodes are then added greedily for the best
detour / cut-off / coverage gain per km, and finally redundant edges are
pruned while the targets still hold.
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

def candidates(city, sep=2.0, maxn=220):
    P=np.array(city['people'],float); peaks=np.array(city['peaks'],float)
    # smoothed pop (within 1.5km) for node selection
    tree=cKDTree(P[:,:2]); idx=tree.query_ball_point(P[:,:2],r=1.5)
    smooth=np.array([P[ii,2].sum() for ii in idx])
    order=np.argsort(-smooth)
    chosen=list(peaks)
    for i in order:
        if len(chosen)>=maxn: break
        p=P[i,:2]
        if np.hypot(*(np.array(chosen)-p).T).min()>=sep: chosen.append(p)
    return np.array(chosen), P, peaks

def cand_edges(nodes, k=10, maxd=9.0):
    tree=cKDTree(nodes); d,ii=tree.query(nodes,k=k+1)
    edges=set()
    for a in range(len(nodes)):
        for dd,b in zip(d[a][1:],ii[a][1:]):
            if dd<=maxd: edges.add((min(a,int(b)),max(a,int(b))))
    try:
        for t in Delaunay(nodes).simplices:
            for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])):
                if np.hypot(*(nodes[a]-nodes[b]))<=maxd: edges.add((min(a,b),max(a,b)))
    except Exception: pass
    return sorted(edges)

def edge_cover(nodes,edges,P):
    """list of arrays of people-cell indices within 1km of segment"""
    tree=cKDTree(P[:,:2]); covers=[]
    for a,b in edges:
        p,q=nodes[a],nodes[b]; L=np.hypot(*(q-p)); m=max(2,int(L/0.25)+1)
        pts=p+(q-p)*np.linspace(0,1,m)[:,None]
        cand=set()
        for s in tree.query_ball_point(pts,r=1.05): cand.update(s)
        cand=np.array(sorted(cand))
        if len(cand)==0: covers.append(cand); continue
        X=P[cand,:2]; v=q-p; t=np.clip(((X-p)@v)/(v@v),0,1)
        dist=np.hypot(*(X-(p+t[:,None]*v)).T)
        covers.append(cand[dist<=1.0])
    return covers


def build2(city, sep=2.0, maxn=220, cover_target=0.72, detour_target=1.33,
           cut_target=0.025, alpha=1.0, w_det=3.0, w_cut=2.0, w_cov=0.5):
    nodes,P,peaks=candidates(city,sep,maxn); n=len(nodes); npeak=len(peaks); tot=P[:,2].sum()
    edges=cand_edges(nodes); covers=edge_cover(nodes,edges,P)
    elen=np.array([np.hypot(*(nodes[a]-nodes[b])) for a,b in edges])
    covered=np.zeros(len(P),bool); selected=set()
    parent=list(range(n))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra==rb: return False
        parent[ra]=rb; return True
    # backbone: MST over peaks in candidate-graph metric, expand shortest paths
    gains0=np.array([P[c,2].sum() if len(c) else 0 for c in covers])/tot
    wgt=np.maximum(0.2, elen-25.0*gains0)
    Gc=coo_matrix((np.r_[wgt,wgt],(np.r_[[e[0] for e in edges],[e[1] for e in edges]],
                                   np.r_[[e[1] for e in edges],[e[0] for e in edges]])),shape=(n,n)).tocsr()
    dist,pred=dijkstra(Gc,indices=list(range(npeak)),return_predecessors=True)
    # Prim over peaks
    in_mst=[False]*npeak; in_mst[0]=True; edge_index={e:i for i,e in enumerate(edges)}
    for _ in range(npeak-1):
        best=None
        for i in range(npeak):
            if not in_mst[i]: continue
            for j in range(npeak):
                if in_mst[j]: continue
                if best is None or dist[i,j]<best[0]: best=(dist[i,j],i,j)
        _,i,j=best; in_mst[j]=True
        # path i -> j via pred[i]
        cur=j
        while cur!=i and cur>=0:
            pr=pred[i,cur]
            if pr<0: break
            e=(min(pr,cur),max(pr,cur))
            if e in edge_index:
                ei=edge_index[e]
                if ei not in selected:
                    selected.add(ei); covered[covers[ei]]=True
            cur=pr
    for e in selected: union(*edges[e])
    # force connect remaining peak components
    while len({find(i) for i in range(npeak)})>1:
        netnodes={}
        for i in range(npeak): netnodes.setdefault(find(i),[]).append(i)
        for e in selected:
            for x in edges[e]: netnodes.setdefault(find(x),[]).append(x)
        main=max(netnodes.values(),key=len); best=None
        for root,ns in netnodes.items():
            if ns is main: continue
            for a in ns:
                d=np.hypot(*(nodes[main]-nodes[a]).T); j=int(np.argmin(d))
                if best is None or d[j]<best[0]: best=(d[j],a,main[j])
        _,a,b=best; e=(min(a,b),max(a,b))
        if e in edges: ei=edges.index(e)
        else:
            edges.append(e); covers.append(np.array([],dtype=int)); elen=np.append(elen,np.hypot(*(nodes[a]-nodes[b]))); ei=len(edges)-1
        selected.add(ei); union(a,b)
    innet=set(range(npeak))|{x for e in selected for x in edges[e]}
    # frontier coverage expansion
    while covered.dot(P[:,2]) < cover_target*tot:
        gains=np.array([P[c[~covered[c]],2].sum() if len(c) else 0 for c in covers])/tot
        ratio=gains/(elen**alpha)
        for e,(a,b) in enumerate(edges):
            if e in selected or (a not in innet and b not in innet): ratio[e]=-1
        e=int(np.argmax(ratio))
        if gains[e]<=0: break
        selected.add(e); covered[covers[e]]=True; innet.update(edges[e])
    # chord candidates among network nodes (for cycles/shortcuts)
    existing=set(edges); inlist=sorted(innet)
    tt=cKDTree(nodes[inlist]); dd,ii=tt.query(nodes[inlist],k=min(9,len(inlist)))
    newedges=[]
    for ai,a in enumerate(inlist):
        for d,j in zip(dd[ai][1:],ii[ai][1:]):
            b=inlist[j]; e=(min(a,b),max(a,b))
            if d<=12.0 and e not in existing:
                existing.add(e); newedges.append(e)
    if newedges:
        covers.extend(edge_cover(nodes,newedges,P)); edges.extend(newedges)
        elen=np.append(elen,[np.hypot(*(nodes[a]-nodes[b])) for a,b in newedges])
    # extra edges for detour/cut/coverage (reuse logic via closure copies)
    def graph():
        sel=sorted(selected); L=elen[sel]
        G=coo_matrix((np.r_[L,L],(np.r_[[edges[e][0] for e in sel],[edges[e][1] for e in sel]],
                                   np.r_[[edges[e][1] for e in sel],[edges[e][0] for e in sel]])),shape=(n,n)).tocsr()
        return sel,L,G
    E=np.hypot(peaks[:,None,0]-peaks[None,:,0],peaks[:,None,1]-peaks[None,:,1])
    iu=np.triu_indices(npeak,1)
    def bridges_cut():
        sel=sorted(selected); adj=[[] for _ in range(n)]
        for ei,e in enumerate(sel):
            a,b=edges[e]; adj[a].append((b,ei)); adj[b].append((a,ei))
        disc=[-1]*n; low=[0]*n; br=set(); timer=[0]
        import sys; sys.setrecursionlimit(100000)
        def dfs(u,pe):
            disc[u]=low[u]=timer[0]; timer[0]+=1
            for v,ei in adj[u]:
                if ei==pe: continue
                if disc[v]==-1:
                    dfs(v,ei); low[u]=min(low[u],low[v])
                    if low[v]>disc[u]: br.add(sel[ei])
                else: low[u]=min(low[u],disc[v])
        for i in range(n):
            if disc[i]==-1 and adj[i]: dfs(i,-1)
        par=list(range(n))
        def f(x):
            while par[x]!=x: par[x]=par[par[x]]; x=par[x]
            return x
        for e in sel:
            if e not in br: par[f(edges[e][0])]=f(edges[e][1])
        held={}
        for i in range(npeak): held[f(i)]=held.get(f(i),0)+1
        from collections import defaultdict
        tree=defaultdict(list)
        for e in br:
            a,b=edges[e]; tree[f(a)].append((f(b),elen[e],e)); tree[f(b)].append((f(a),elen[e],e))
        root=f(0); order=[root]; par2={root:None}; pw={}
        for u in order:
            for v,w,e in tree[u]:
                if v not in par2: par2[v]=u; pw[v]=(w,e); order.append(v)
        below={u:held.get(u,0) for u in order}; cut=0.0; cut_edges=set()
        for u in reversed(order):
            if par2[u] is not None:
                below[par2[u]]+=below[u]
                if 0<below[u]<npeak: cut+=pw[u][0]; cut_edges.add(pw[u][1])
        return cut/elen[sel].sum(), br, f, cut_edges, tree
    for it in range(400):
        sel,L,G=graph(); Dall=dijkstra(G,indices=list(range(npeak)))
        D=Dall[:,:npeak]; det=float(np.mean(D[iu]/E[iu]))
        cut,br,comp,cut_edges,tree=bridges_cut()
        cov=covered.dot(P[:,2])/tot
        if det<=detour_target and cut<=cut_target and cov>=cover_target: break
        gains_cov=np.array([P[c[~covered[c]],2].sum() if len(c) else 0 for c in covers])/tot
        # bridge-tree parent/depth/prefix cut-km from root for bypass queries
        root=comp(0); par={root:None}; depth={root:0}; pref={root:0.0}; order=[root]
        for u in order:
            for v,_w,e in tree[u]:
                if v not in par:
                    par[v]=u; depth[v]=depth[u]+1
                    pref[v]=pref[u]+(elen[e] if e in cut_edges else 0.0); order.append(v)
        def bypass(ca,cb):
            if ca==cb or ca not in par or cb not in par: return 0.0
            a,b=ca,cb
            while depth[a]>depth[b]: a=par[a]
            while depth[b]>depth[a]: b=par[b]
            while a!=b: a=par[a]; b=par[b]
            return pref[ca]+pref[cb]-2*pref[a]
        totlen=L.sum(); best=None
        # vectorized detour gain
        A=np.array([edges[e][0] for e in range(len(edges))]); B=np.array([edges[e][1] for e in range(len(edges))])
        # Dall: npeak x n ; for each edge, via = min(Da_i+len+Db_j, Db_i+len+Da_j)
        Da=Dall[:,A]; Db=Dall[:,B]  # npeak x E
        # imp mean over peak pairs: loop edges but with matrix ops (50x50) - restrict to plausible edges
        cand=[e for e in range(len(edges)) if e not in selected and (edges[e][0] in innet or edges[e][1] in innet)]
        for e in cand:
            a,b=edges[e]
            via=np.minimum(Dall[:,a][:,None]+elen[e]+Dall[:,b][None,:],
                           Dall[:,b][:,None]+elen[e]+Dall[:,a][None,:])
            dgain=float(np.mean(np.maximum(0,D-via)[iu]/E[iu]))
            bgain=bypass(comp(a),comp(b))/totlen
            score=(w_det*dgain + w_cut*bgain + w_cov*gains_cov[e]) / elen[e]
            # only count gains toward unmet targets
            if det<=detour_target: score-=w_det*dgain/elen[e]
            if cut<=cut_target: score-=w_cut*bgain/elen[e]
            if cov>=cover_target: score-=w_cov*gains_cov[e]/elen[e]
            if best is None or score>best[0]: best=(score,e)
        if best is None or best[0]<=1e-9: break
        e=best[1]; selected.add(e); covered[covers[e]]=True; innet.update(edges[e])
    # prune redundant edges while keeping targets (with small slack)
    def internal_metrics():
        # all selected track must hang off the peak component (loose track scores nothing)
        adj={}
        for e in selected:
            a,b=edges[e]; adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        seen={0}; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if v not in seen: seen.add(v); stack.append(v)
        if any(edges[e][0] not in seen for e in selected): return 0.0,9e9,9e9
        covmask=np.zeros(len(P),bool)
        for e in selected: covmask[covers[e]]=True
        cov=float(covmask.dot(P[:,2])/tot)
        sel2,L,G=graph(); Dall=dijkstra(G,indices=list(range(npeak)))
        if not np.isfinite(Dall[:,:npeak]).all(): return cov,9e9,9e9
        det=float(np.mean(Dall[:,:npeak][iu]/E[iu]))
        cut,br,comp,cut_edges,tree=bridges_cut()
        return cov,det,cut
    bcov,bdet,bcut=internal_metrics()
    cov_floor=min(bcov,cover_target)-0.005
    det_ceil=max(bdet,detour_target)+0.015
    cut_ceil=max(bcut,cut_target)+0.005
    def internal_ok():
        cov,det,cut=internal_metrics()
        return cov>=cov_floor and det<=det_ceil and cut<=cut_ceil
    improved=True
    while improved:
        improved=False
        for e in sorted(selected,key=lambda e:-elen[e]):
            selected.discard(e)
            if internal_ok():
                improved=True
            else:
                selected.add(e)
    sel=sorted(selected)
    used=sorted(set(range(npeak))|{x for e in sel for x in edges[e]})
    remap={o:i for i,o in enumerate(used)}
    return {"nodes":nodes[used].tolist(),"links":[[remap[edges[e][0]],remap[edges[e][1]]] for e in sel],
            "peaks":[remap[i] for i in range(npeak)]}

def design(city):
    P = np.array(city["people"], float)
    share_dense = float(P[P[:, 2] > 2000, 2].sum() / P[:, 2].sum())
    cover_target = float(np.clip(0.24 + 0.70 * share_dense, 0.56, 0.76))
    return build2(city, cover_target=cover_target, detour_target=1.35, cut_target=0.027)


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    try:
        net = design(city)
    except Exception:
        peaks = city["peaks"]
        net = {"nodes": peaks,
               "links": [[i, i + 1] for i in range(len(peaks) - 1)],
               "peaks": list(range(len(peaks)))}
    json.dump(net, open(sys.argv[2], "w"))

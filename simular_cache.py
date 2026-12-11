import sys, os, time, math, pickle, collections
sys.path.insert(0, os.getcwd())
from src.models.base.application import aplicacion
aplicacion.profiler_habilitado = False
from src.models.enums.notation import Notation
aplicacion.set_pagina_red_muestra("A"); aplicacion.indexado_llegada = Notation.LIL_ENDIAN; aplicacion.set_notacion(Notation.LIL_ENDIAN)
from src.controllers.manager import Manager
import src.strategies.q_nodes as qn
from src.strategies import _qnodes_worker as w
N=int(sys.argv[1]); estado="1"*N
tpm=Manager(estado).cargar_red()
q=qn.QNodes(tpm)
trace=[]   # (ciclo, k, ancho, clave_union, duracion)
state={"ciclo":-1,"omegas":None,"k":0}
orig=qn.QNodes.funcion_submodular
def fs(self, deltas, omegas):
    sig=repr(omegas)
    if sig!=state["omegas"] or state["k"]==0 and False:
        state["ciclo"]+=1; state["omegas"]=sig; state["k"]=0
    k=state["k"]; state["k"]+=1
    a,e=w.claves_de([deltas,*omegas])
    t=time.perf_counter(); r=orig(self,deltas,omegas); d=time.perf_counter()-t
    trace.append((state["ciclo"],k,(tuple(a),tuple(e)),d))
    return r
qn.QNodes.funcion_submodular=fs
t=time.perf_counter(); q.aplicar_estrategia(estado,estado,estado,estado); T=time.perf_counter()-t
print("T_seq",round(T,2),"llamadas",len(trace))
# fallos reales: primera aparición de la clave de unión
vistos=set(); miss=[]; hit=[]
cost={}
for c,k,key,d in trace:
    if key not in vistos: vistos.add(key); miss.append(d); cost[key]=d
    else: hit.append(d)
print("claves unicas",len(miss),"coste medio fallo ms",round(1e3*sum(miss)/len(miss),3),"coste medio acierto ms",round(1e3*sum(hit)/max(len(hit),1),3))
hit_cost=sum(hit)/max(len(hit),1)
ciclos=collections.defaultdict(list)
for c,k,key,d in trace: ciclos[c].append((k,key))
def sim(P, politica, umbral=4):
    caches=[set() for _ in range(P)]; padre=set(); wall=0.0; trabajo=0.0
    for c in sorted(ciclos):
        tareas=ciclos[c]; d=len(tareas)
        def coste(cache,key):
            if key in cache: return hit_cost
            cache.add(key); return cost[key]
        if d<umbral:
            tt=sum(coste(padre,key) for _,key in tareas); wall+=tt; trabajo+=tt; continue
        n=min(P,d)
        carga=[0.0]*n
        if politica=="intercalado":
            for k,key in tareas: carga[k%n]+=coste(caches[k%n],key)
        elif politica=="afinidad":   # la clave decide el trabajador -> cada clave se calcula una vez en total
            for k,key in tareas:
                o=hash(key)%P
                carga[o%n if o<n else o%n]+=0  # placeholder
            carga=[0.0]*P
            for k,key in tareas:
                o=hash(key)%P; carga[o]+=coste(caches[o],key)
        wall+=max(carga); trabajo+=sum(carga)
    return wall,trabajo
print("\nPrediccion de solo-computo (sin arranque ni IPC), caches por proceso:")
print(f"{'P':>3} {'politica':>12} {'t_par_s':>8} {'acel':>6} {'trabajo_total/T_seq':>20}")
for P in (1,2,4,8):
    for pol in ("intercalado","afinidad"):
        wall,trab=sim(P,pol)
        print(f"{P:>3} {pol:>12} {wall:>8.2f} {sum(d for *_,d in trace)/wall:>6.2f} {trab/sum(d for *_,d in trace):>20.2f}")

# ---- v2: cache de resultados compartida en el padre; solo se despachan claves NUEVAS ----
print("\nv2: el padre guarda emd por clave y despacha solo fallos (LPT entre P trabajadores):")
conocidas=set(); ciclos_fallos={}
for c in sorted(ciclos):
    nuevos={}
    for k,key in ciclos[c]:
        if key not in conocidas and key not in nuevos: nuevos[key]=cost[key]
    conocidas.update(nuevos); ciclos_fallos[c]=sorted(nuevos.values(),reverse=True)
anchos=[len(v) for v in ciclos_fallos.values()]
import statistics
print("ciclos:",len(anchos)," fallos por ciclo: media",round(sum(anchos)/len(anchos),2),"max",max(anchos),
      " ciclos con >=2 fallos:",sum(a>=2 for a in anchos)," con 0:",sum(a==0 for a in anchos))
Ttot=sum(d for *_,d in trace)
def lpt(costes,P):
    carga=[0.0]*P
    for c in costes: i=carga.index(min(carga)); carga[i]+=c
    return max(carga)
for ovh in (0.0, 0.0005):
    print(f"\n  sobrecoste por ciclo despachado = {ovh*1e3:.1f} ms")
    for P in (1,2,4,8,16,10**6):
        wall=0.0
        for c,v in ciclos_fallos.items():
            if not v: continue
            if len(v)==1 or P==1: wall+=sum(v)
            else: wall+=lpt(v,min(P,len(v)))+ovh
        print(f"   P={P if P<1e5 else 'inf':>4}: t={wall:6.2f}s  acel={Ttot/wall:5.2f}")

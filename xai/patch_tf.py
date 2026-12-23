#!/usr/bin/env python3
"""Ensina o motor TF a salvar os pesos do melhor estado (opcional, por HCPA_WEIGHTS_OUT),
como o motor PT ja faz. SO DEPOIS DA BATERIA: mudar v2/engine com a bateria rodando quebra
a comparabilidade (os jobs copiam o motor no inicio).

  python3 v2/xai/patch_tf.py --verifica     # aplica numa copia temporaria e compila; nao toca no motor
  python3 v2/xai/patch_tf.py --aplica       # ESPERA nenhum job da B1..B5 ainda por comecar; aplica (idempotente)
  python3 v2/xai/patch_tf.py --aplica --agora   # aplica ja, sem esperar (decisao manual)
  python3 v2/xai/patch_tf.py --reverte      # devolve o motor ao original (= B1; sha256 conferido)

Decisao do usuario (14/11/2026): o retreino TF da XAI fica POR ULTIMO, depois das baterias B4
(2 GPUs) e B5 (6 GPUs), que exigem o motor identico ao da B1 (codigo_referencia.sha256). A
agenda (v2/xai/agenda_xai.sh) chama `--aplica` quando B1..B3 terminam; o `--aplica` entao
fica esperando (consulta `BATERIA_ATE=B5 bateria.py motor-livre` a cada 15 min) e a agenda
espera junto. `motor-livre` = nenhum bloco ainda por COMECAR (todos prontos, em FALHA ou
rodando com a copia do motor ja feita em .jobtmp/<job>/engine): o retreino TF roda junto com os
ultimos jobs da B4/B5, sem mudar o que eles executam. Bloco que precise ser relancado depois
disso fica retido pelo bateria.py (motor != B1) ate `--reverte`. Se a B4/B5 for abandonada,
`--aplica --agora` em outro terminal libera: a chamada que esta esperando ve o patch e segue.
--reverte (com travas: retreino TF da XAI fora da fila e pesos .npz prontos; --forca ignora)
fica para o caso de o patch ter sido aplicado antes da B4/B5.

Sem HCPA_WEIGHTS_OUT o motor se comporta exatamente como antes. Formato: .npz com w0000..wNNNN
na ordem de model.weights, `nomes` e `epoca` (lido por v2/xai/mapas_tf.py).
"""
import argparse
import os
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

ALVO = Path(__file__).resolve().parents[1] / "engine" / "train_tf.py"
ANCORA = """    # ---- teste com o melhor estado
    for v, val in zip(model.weights, best["w"]):
        v.assign(val)
"""
NOVO = ANCORA + """    # pesos do melhor estado, so se pedido (explicabilidade: v2/xai/README.md)
    _wout = os.environ.get("HCPA_WEIGHTS_OUT", "").strip()
    if _wout and main_rank:
        np.savez(_wout, epoca=best["epoch"], nomes=np.array([v.name for v in model.weights]),
                 **{f"w{i:04d}": val for i, val in enumerate(best["w"])})
        log(f"[pesos] melhor estado (epoca {best['epoch']}) salvo em {_wout}")
"""


def aplica(caminho: Path) -> str:
    txt = caminho.read_text()
    if NOVO in txt:
        return "ja aplicado"
    if txt.count(ANCORA) != 1:
        raise SystemExit(f"ancora nao encontrada exatamente uma vez em {caminho}; nada mudou")
    caminho.write_text(txt.replace(ANCORA, NOVO))
    py_compile.compile(str(caminho), doraise=True)
    return "aplicado"


def reverte(caminho: Path) -> str:
    txt = caminho.read_text()
    if NOVO not in txt:
        return "nao estava aplicado (motor original)"
    caminho.write_text(txt.replace(NOVO, ANCORA))
    py_compile.compile(str(caminho), doraise=True)
    return "revertido"


def travas_reverte():
    """Motivos para NAO reverter agora (lista vazia = pode)."""
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from treino_xai import arquivo_pesos
    motivos = []
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j"], capture_output=True, text=True)
    if r.returncode != 0:
        motivos.append("squeue falhou; nao da para saber se o retreino TF da XAI esta na fila")
    elif any(j.startswith("xai_") and "tensorflow" in j for j in r.stdout.split()):
        motivos.append("retreino TF da XAI ainda na fila ou rodando (squeue: xai_*tensorflow*)")
    if not any(all(arquivo_pesos(ap, a).exists() for ap in ("tensorflow_base", "tensorflow_opt"))
               for a in ("gh200", "h100")):
        motivos.append("pesos TF da XAI (v2/xai/pesos/tensorflow_*.npz) ainda nao existem")
    return motivos


def confere_referencia():
    import hashlib
    ref = Path(__file__).resolve().parents[1] / "baterias" / "codigo_referencia.sha256"
    h = hashlib.sha256(ALVO.read_bytes()).hexdigest()
    for ln in ref.read_text().splitlines():
        if ln.split()[-1].endswith("engine/train_tf.py"):
            return "sha256 = referencia da B1: ok" if ln.split()[0] == h else "sha256 DIFERE da referencia da B1"
    return "train_tf.py fora da referencia"


ESPERA_S = 900


def espera_baterias():
    """Bloqueia ate nenhum bloco da B1..B5 ainda ter de comecar (bateria.py motor-livre) ou ate
    alguem aplicar o patch por fora (--aplica --agora)."""
    import subprocess
    import time
    raiz = Path(__file__).resolve().parents[2]
    env = dict(os.environ, BATERIA_ATE="B5")
    avisou = False
    while True:
        if NOVO in ALVO.read_text():
            return
        r = subprocess.run([sys.executable, str(raiz / "v2" / "baterias" / "bateria.py"), "motor-livre"],
                           env=env, cwd=raiz, capture_output=True, text=True)
        if r.returncode == 0:
            return
        if not avisou:
            msg = (f"[{time.strftime('%F %T')}] patch TF da XAI aguardando o ultimo job da B4/B5 (2 e 6 GPUs) comecar; "
                   f"liberar antes: python3 v2/xai/patch_tf.py --aplica --agora")
            print(msg, file=sys.stderr, flush=True)
            try:                                   # a agenda captura nossa saida; isto aparece ja no log dela
                with open(raiz / "logs" / "agenda_xai.log", "a") as f:
                    f.write(msg + "\n")
            except OSError:
                pass
            avisou = True
        time.sleep(ESPERA_S)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verifica", action="store_true")
    g.add_argument("--aplica", action="store_true")
    g.add_argument("--reverte", action="store_true")
    ap.add_argument("--forca", action="store_true", help="reverte mesmo com as travas")
    ap.add_argument("--agora", action="store_true", help="aplica sem esperar B4/B5")
    a = ap.parse_args()
    if a.verifica:
        with tempfile.TemporaryDirectory() as d:
            copia = Path(d) / "train_tf.py"
            shutil.copy(ALVO, copia)
            print("verificacao:", aplica(copia), "-> compila: ok")
            for nome in ("main_rank", "log(", "np.", "os.environ"):
                if nome not in copia.read_text():
                    sys.exit(f"o motor nao tem {nome}; revisar o patch")
        print(f"motor intacto: {ALVO}")
    elif a.reverte:
        motivos = [] if a.forca else travas_reverte()
        if motivos and NOVO in ALVO.read_text():
            sys.exit("nao revertido: " + "; ".join(motivos) + " (--forca ignora)")
        print(f"{ALVO}: {reverte(ALVO)}; {confere_referencia()}")
    else:
        if not a.agora:
            espera_baterias()
        print(f"{ALVO}: {aplica(ALVO)}")


if __name__ == "__main__":
    main()

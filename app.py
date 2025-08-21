import json
import os
import socket
import time
import gc
from typing import Generator, Tuple
from flask import Flask, Response, request, send_file, jsonify, g
import pandas as pd

from rl_blockchain import full_pipeline, build_validator_registry, simulate_iter, EnergyModel

app = Flask(__name__)

# 简易内存缓存与运行状态
DATA_CACHE = {
    'csv_sig': None,
    'raw_df': None,
    'processed_df': None,
    'registry': None,
    'meta': None,
}
LAST_TICK = {
    'height': 0,
    'rl_metrics': None,
    'pos_metrics': None,
}

# 运维与性能指标（进程内统计）
METRICS = {
    'cache_hits': 0,
    'cache_misses': 0,
    'requests_total': 0,
    'requests_ms_total': 0.0,
    'stream_inits': 0,
    'stream_init_ms_total': 0.0,
}
LAST_ERRORS = []  # 最近错误日志（最多保留50条）


def _log_error(msg: str, context: str = '') -> None:
    entry = {
        'time': int(time.time()),
        'context': context,
        'message': str(msg)[:500],
    }
    LAST_ERRORS.append(entry)
    # 仅保留近期50条
    if len(LAST_ERRORS) > 50:
        del LAST_ERRORS[:-50]


def _csv_signature(path: str) -> Tuple[str, int, int]:
    st = os.stat(path)
    return (os.path.abspath(path), int(st.st_mtime), int(st.st_size))


@app.before_request
def _before_request_timer():
    g._t0 = time.time()


@app.after_request
def _after_request_timer(response):
    try:
        t0 = getattr(g, '_t0', None)
        if t0 is not None and request.path != '/stream':  # SSE长期连接不纳入通用响应时长
            dt = (time.time() - t0) * 1000.0
            METRICS['requests_total'] += 1
            METRICS['requests_ms_total'] += dt
    except Exception as e:
        _log_error(e, context='after_request')
    return response


def load_data_cached(csv_path: str = 'largeData.csv') -> Tuple[pd.DataFrame, pd.DataFrame]:
    sig = _csv_signature(csv_path)
    if DATA_CACHE['csv_sig'] != sig or DATA_CACHE['processed_df'] is None or DATA_CACHE['registry'] is None:
        METRICS['cache_misses'] += 1
        # 释放旧对象，尽可能回收
        DATA_CACHE['raw_df'] = None
        DATA_CACHE['processed_df'] = None
        DATA_CACHE['registry'] = None
        gc.collect()
        # 读取与流水线
        raw_df = pd.read_csv(csv_path, dtype={'Burnt Fees': 'string'}, low_memory=False)
        train, val, test, processed_dim, meta = full_pipeline(raw_df)
        processed_df = pd.concat([train, val, test]).reset_index(drop=True)
        registry = build_validator_registry(raw_df, processed_df)
        # 缓存
        DATA_CACHE['csv_sig'] = sig
        DATA_CACHE['raw_df'] = raw_df  # 如内存紧张，可设为 None
        DATA_CACHE['processed_df'] = processed_df
        DATA_CACHE['registry'] = registry
        DATA_CACHE['meta'] = meta
        # 丢弃中间变量
        del train, val, test
        gc.collect()
    else:
        METRICS['cache_hits'] += 1
    return DATA_CACHE['processed_df'], DATA_CACHE['registry']


@app.route('/')
def index():
    return send_file('web/index.html')


@app.route('/healthz')
def healthz():
    proc = DATA_CACHE['processed_df']
    reg = DATA_CACHE['registry']
    req_avg_ms = (METRICS['requests_ms_total'] / METRICS['requests_total']) if METRICS['requests_total'] else 0.0
    stream_init_avg_ms = (METRICS['stream_init_ms_total'] / METRICS['stream_inits']) if METRICS['stream_inits'] else 0.0
    hits = METRICS['cache_hits']
    misses = METRICS['cache_misses']
    hit_rate = (hits / (hits + misses)) if (hits + misses) else 0.0
    info = {
        'ok': True,
        'csv_sig': DATA_CACHE['csv_sig'],
        'cache': {
            'processed_rows': int(len(proc)) if proc is not None else 0,
            'registry_rows': int(len(reg)) if reg is not None else 0,
            'hits': hits,
            'misses': misses,
            'hit_rate': round(hit_rate, 4),
        },
        'requests': {
            'total': METRICS['requests_total'],
            'avg_ms': round(req_avg_ms, 2),
        },
        'stream': {
            'inits': METRICS['stream_inits'],
            'init_avg_ms': round(stream_init_avg_ms, 2),
        },
        'errors': {
            'recent_count': len(LAST_ERRORS),
            'recent': LAST_ERRORS[-5:],  # 仅返回最近5条详情
        },
        'last_tick': {
            'height': LAST_TICK['height'],
            'rl_metrics': LAST_TICK['rl_metrics'],
            'pos_metrics': LAST_TICK['pos_metrics'],
        },
        'time': int(time.time()),
    }
    return jsonify(info)


@app.route('/stream')
def stream():
    # 基本仿真参数
    steps = int(request.args.get('steps', 200))
    model_path = request.args.get('model', 'ppo_validator_selection.zip')
    candidate_cap = int(request.args.get('candidate_cap', 0))
    # 能耗模型参数（均为可选）
    try:
        energy = EnergyModel(
            cpu_watts_active=float(request.args.get('cpu_watts_active', 15.0)),
            memory_j_per_mb=float(request.args.get('memory_j_per_mb', 0.005)),
            net_j_per_mb=float(request.args.get('net_j_per_mb', 0.02)),
            storage_j_per_mb=float(request.args.get('storage_j_per_mb', 0.01)),
            peers=int(request.args.get('peers', 8)),
            per_candidate_bytes=int(request.args.get('per_candidate_bytes', 128)),
            alpha_size=float(request.args.get('alpha_size', 1.0)),
            beta_gas_overhead=float(request.args.get('beta_gas_overhead', 0.5)),
            peer_scale_k=float(request.args.get('peer_scale_k', 0.5)),
        )
    except Exception as e:
        _log_error(e, context='parse_energy_params')
        energy = EnergyModel()

    def event_stream() -> Generator[str, None, None]:
        # 初始化数据与缓存
        t0 = time.time()
        processed_df, registry = load_data_cached('largeData.csv')
        total_steps = min(steps, len(processed_df))
        # 首包（初始化）
        init_payload = {'type': 'init', 'total_steps': total_steps}
        yield f"data: {json.dumps(init_payload)}\n\n"
        # 统计初始化耗时
        init_ms = (time.time() - t0) * 1000.0
        METRICS['stream_inits'] += 1
        METRICS['stream_init_ms_total'] += init_ms
        try:
            for tick in simulate_iter(processed_df, registry, model_path, steps=steps, energy=energy, candidate_cap=candidate_cap):
                LAST_TICK['height'] = tick.get('step', LAST_TICK['height'])
                LAST_TICK['rl_metrics'] = tick.get('rl_metrics')
                LAST_TICK['pos_metrics'] = tick.get('pos_metrics')
                yield f"data: {json.dumps({'type': 'tick', **tick})}\n\n"
        except Exception as e:
            _log_error(e, context='stream_loop')
            err = {'type': 'error', 'message': str(e)}
            yield f"data: {json.dumps(err)}\n\n"
        # 结束
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return Response(event_stream(), mimetype='text/event-stream', headers={'Cache-Control': 'no-cache'})


def find_free_port(base: int = 5000, max_tries: int = 20) -> int:
    for p in range(base, base + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(('0.0.0.0', p))
                return p
            except OSError:
                continue
    return base


if __name__ == '__main__':
    base_port = int(os.environ.get('PORT', '5000'))
    port = find_free_port(base_port, max_tries=20)
    print(f"Serving on http://localhost:{port}/", flush=True)
    app.run(host='0.0.0.0', port=port, debug=False)
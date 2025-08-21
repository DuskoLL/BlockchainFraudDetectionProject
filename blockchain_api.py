#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于PPO模型的区块链系统 - 简化Web API服务
专注于实时出块信息展示
"""

import json
import time
import threading
from typing import Generator, Dict, Any
from datetime import datetime
from flask import Flask, Response, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import socket

from blockchain_engine import PPOBlockchain

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局区块链实例
blockchain_instance = None
blockchain_lock = threading.Lock()

# 系统状态
system_status = {
    'initialized': False,
    'mining_active': False,
    'last_block_time': 0,
    'total_requests': 0,
    'errors': []
}

def find_free_port(base: int = 5001, max_tries: int = 20) -> int:
    """查找可用端口，从 base 开始递增尝试，最多尝试 max_tries 次"""
    port = base
    for _ in range(max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("", port))
                return port
            except OSError:
                port += 1
    # 如果没有找到，回退到系统分配
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]

def get_blockchain() -> PPOBlockchain:
    """获取区块链实例（线程安全）"""
    global blockchain_instance
    
    with blockchain_lock:
        if blockchain_instance is None:
            try:
                print("正在初始化区块链实例...")
                blockchain_instance = PPOBlockchain()
                system_status['initialized'] = True
                system_status['mining_active'] = blockchain_instance.mining_active
                system_status['last_block_time'] = time.time()
                print(f"区块链实例初始化完成，矿工数量: {len(blockchain_instance.miners)}")
            except Exception as e:
                print(f"区块链初始化失败: {e}")
                system_status['errors'].append({
                    'time': time.time(),
                    'error': str(e),
                    'context': 'blockchain_initialization'
                })
                raise e
    
    return blockchain_instance

def log_error(error: str, context: str = ''):
    """记录错误日志"""
    system_status['errors'].append({
        'time': time.time(),
        'error': error,
        'context': context
    })
    # 只保留最近20个错误
    if len(system_status['errors']) > 20:
        system_status['errors'] = system_status['errors'][-20:]

@app.before_request
def before_request():
    """请求前处理"""
    system_status['total_requests'] += 1

@app.route('/')
def index():
    """主页 - 返回区块链前端界面"""
    return send_from_directory('web', 'blockchain.html')

@app.route('/<path:filename>')
def serve_static(filename):
    """提供静态文件服务"""
    return send_from_directory('web', filename)

@app.route('/api/status')
def api_status():
    """获取系统状态"""
    try:
        blockchain = get_blockchain()
        state = blockchain.get_blockchain_state()
        system_status['mining_active'] = blockchain.mining_active
        
        return jsonify({
            'success': True,
            'system_status': system_status,
            'blockchain_state': state,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_status')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/blocks')
def api_blocks():
    """获取最近的区块列表"""
    try:
        blockchain = get_blockchain()
        limit = min(int(request.args.get('limit', 20)), 100)
        
        recent_blocks = blockchain.chain[-limit:] if blockchain.chain else []
        blocks_data = []
        
        def format_ppo_action(ppo_action):
            """将PPO动作参数转换为易懂的描述"""
            if ppo_action is None:
                return "标准选择"
            
            try:
                # 处理不同类型的ppo_action
                if isinstance(ppo_action, (list, tuple)):
                    if len(ppo_action) == 0:
                        return "标准选择"
                    action_val = float(ppo_action[0])
                elif isinstance(ppo_action, (int, float)):
                    action_val = float(ppo_action)
                else:
                    return "自适应策略"
                
                if action_val < 0.2:
                    return "保守策略"
                elif action_val < 0.4:
                    return "稳健策略"
                elif action_val < 0.6:
                    return "平衡策略"
                elif action_val < 0.8:
                    return "积极策略"
                else:
                    return "激进策略"
            except:
                return "自适应策略"
        
        for block in reversed(recent_blocks):
            blocks_data.append({
                'height': block.height,
                'timestamp': block.timestamp,
                'proposer_index': block.proposer_index,
                'hash': block.hash[:16] + '...',
                'transaction_count': len(block.transactions),
                'block_reward': round(block.block_reward, 4),
                'ppo_action': block.ppo_action,
                'ppo_strategy': format_ppo_action(block.ppo_action),
                'ppo_confidence': round(block.ppo_confidence, 3) if block.ppo_confidence else 0,
                'selection_time_ms': round(block.selection_time_ms, 2) if block.selection_time_ms else 0,
                'network_latency': round(getattr(block, 'network_latency', 0), 2),
                'validation_efficiency': round(getattr(block, 'validation_efficiency', 0.8), 3),
                'consensus_algorithm': 'PPO' if hasattr(block, 'ppo_action') and block.ppo_action else 'PoS'
            })
        
        return jsonify({
            'success': True,
            'blocks': blocks_data,
            'total_blocks': len(blockchain.chain),
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_blocks')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/block/<int:height>')
def api_block_detail(height: int):
    """获取指定高度的区块详情"""
    try:
        blockchain = get_blockchain()
        
        if height < 0 or height >= len(blockchain.chain):
            return jsonify({
                'success': False,
                'error': '区块高度无效',
                'timestamp': time.time()
            }), 404
        
        block = blockchain.chain[height]
        return jsonify({
            'success': True,
            'block': block.to_dict(),
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_block_detail')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/miners')
def api_miners():
    """获取矿工信息"""
    try:
        blockchain = get_blockchain()
        miners_data = []
        
        # 获取排序方式和数量限制
        sort_by = request.args.get('sort_by', request.args.get('sort', 'stake'))  # 支持sort_by和sort参数
        sort_order = request.args.get('sort_order', request.args.get('order', 'desc'))  # 支持sort_order和order参数
        limit = min(int(request.args.get('limit', 50)), 200)  # 默认显示50个，最多200个
        
        # 处理旧的sort=asc参数兼容性
        if sort_by == 'asc':
            sort_by = 'stake'
            sort_order = 'asc'
        
        # 获取最近活跃的矿工（最近100个区块）
        recent_blocks = blockchain.chain[-100:] if len(blockchain.chain) > 100 else blockchain.chain
        recent_active_miners = set()
        miner_block_counts = {}
        
        for block in recent_blocks:
            if block.proposer_index >= 0:
                recent_active_miners.add(block.proposer_index)
                miner_block_counts[block.proposer_index] = miner_block_counts.get(block.proposer_index, 0) + 1
        
        # 获取所有符合条件的矿工
        eligible_miners = []
        for miner_id, miner in blockchain.miners.items():
            # 只要质押量达到最低要求就包含在内
            if miner.effective_balance >= 32:
                
                eligible_miners.append({
                    'proposer_index': miner.proposer_index,
                    'effective_balance': round(miner.effective_balance, 2),
                    'reputation_score': round(miner.reputation_score, 3),
                    'total_rewards': round(miner.total_rewards, 4),
                    'blocks_proposed': miner.blocks_proposed,
                    'recent_blocks': miner_block_counts.get(miner_id, 0),
                    'is_eligible': miner.is_eligible(blockchain.current_epoch),
                    'slashed': miner.slashed,
                    'last_active_epoch': getattr(miner, 'last_active_epoch', 0)
                })
        
        # 确定排序方向
        reverse_order = sort_order.lower() != 'asc'
        
        # 根据指定方式排序
        if sort_by == 'stake':
            eligible_miners.sort(key=lambda x: x['effective_balance'], reverse=reverse_order)
        elif sort_by == 'reputation':
            eligible_miners.sort(key=lambda x: x['reputation_score'], reverse=reverse_order)
        elif sort_by == 'blocks':
            eligible_miners.sort(key=lambda x: x['blocks_proposed'], reverse=reverse_order)
        elif sort_by == 'rewards':
            eligible_miners.sort(key=lambda x: x['total_rewards'], reverse=reverse_order)
        else:
            # 默认按质押量排序
            eligible_miners.sort(key=lambda x: x['effective_balance'], reverse=reverse_order)
        
        # 限制返回数量
        miners_data = eligible_miners[:limit]
        
        # 统计活跃矿工数量（最近有活动的）
        active_count = len([m for m in eligible_miners if m['recent_blocks'] > 0 or m['is_eligible']])
        
        return jsonify({
            'success': True,
            'miners': miners_data,
            'total_miners': len(blockchain.miners),
            'active_miners': active_count,
            'displayed_miners': len(miners_data),
            'sort_by': sort_by,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_miners')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/transaction', methods=['POST'])
def api_add_transaction():
    """添加新交易"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'success': False,
                'error': '无效的JSON数据',
                'timestamp': time.time()
            }), 400
        
        required_fields = ['sender', 'receiver', 'amount']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'success': False,
                    'error': f'缺少必需字段: {field}',
                    'timestamp': time.time()
                }), 400
        
        blockchain = get_blockchain()
        fee = float(data.get('fee', 0.001))
        
        tx_id = blockchain.add_transaction(
            sender=data['sender'],
            receiver=data['receiver'],
            amount=float(data['amount']),
            fee=fee
        )
        
        return jsonify({
            'success': True,
            'transaction_id': tx_id,
            'message': '交易已添加到交易池',
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_add_transaction')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/mining/control', methods=['POST'])
def api_mining_control():
    """控制挖矿状态"""
    try:
        data = request.get_json()
        action = data.get('action', '').lower()
        
        blockchain = get_blockchain()
        
        if action == 'start':
            blockchain.start_auto_mining()
            system_status['mining_active'] = True
            message = '自动挖矿已启动'
        elif action == 'stop':
            blockchain.stop_auto_mining()
            system_status['mining_active'] = False
            message = '自动挖矿已停止'
        else:
            return jsonify({
                'success': False,
                'error': '无效的操作，请使用 start 或 stop',
                'timestamp': time.time()
            }), 400
        
        return jsonify({
            'success': True,
            'message': message,
            'mining_active': blockchain.mining_active,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_mining_control')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/stream')
def api_stream():
    """实时数据流 - Server-Sent Events"""
    def generate_stream():
        try:
            blockchain = get_blockchain()
            last_block_height = -1
            
            while True:
                try:
                    current_height = len(blockchain.chain) - 1
                    
                    # 检查是否有新区块
                    if current_height > last_block_height:
                        latest_block = blockchain.chain[-1]
                        
                        # 发送新区块信息
                        block_data = {
                            'type': 'new_block',
                            'data': {
                                'height': latest_block.height,
                                'timestamp': latest_block.timestamp,
                                'proposer_index': latest_block.proposer_index,
                                'hash': latest_block.hash,
                                'transaction_count': len(latest_block.transactions),
                                'block_reward': latest_block.block_reward,
                                'ppo_action': latest_block.ppo_action,
                                'ppo_confidence': latest_block.ppo_confidence,
                                'selection_time_ms': latest_block.selection_time_ms,
                                'network_latency': getattr(latest_block, 'network_latency', 0.0),
                                'validation_efficiency': getattr(latest_block, 'validation_efficiency', 0.0),
                                'transactions': [tx.to_dict() for tx in latest_block.transactions]
                            }
                        }
                        
                        yield f"data: {json.dumps(block_data)}\n\n"
                        last_block_height = current_height
                    
                    # 发送系统状态更新
                    status_data = {
                        'type': 'status_update',
                        'data': {
                            'chain_length': len(blockchain.chain),
                            'mining_active': blockchain.mining_active,
                            'pending_transactions': len(blockchain.transaction_pool.pending_txs),
                            'timestamp': time.time()
                        }
                    }
                    
                    yield f"data: {json.dumps(status_data)}\n\n"
                    
                    time.sleep(2)  # 每2秒更新一次
                    
                except Exception as e:
                    error_data = {
                        'type': 'error',
                        'data': {'error': str(e)}
                    }
                    yield f"data: {json.dumps(error_data)}\n\n"
                    time.sleep(5)
                    
        except Exception as e:
            log_error(str(e), 'api_stream')
    
    return Response(
        generate_stream(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Access-Control-Allow-Origin': '*'
        }
    )

@app.route('/api/validate')
def api_validate_chain():
    """验证区块链完整性"""
    try:
        blockchain = get_blockchain()
        is_valid = blockchain.validate_chain()
        
        return jsonify({
            'success': True,
            'is_valid': is_valid,
            'chain_length': len(blockchain.chain),
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_validate_chain')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/performance')
def api_performance_comparison():
    """获取性能对比数据"""
    try:
        blockchain = get_blockchain()
        performance_data = blockchain.get_performance_comparison()
        
        return jsonify({
            'success': True,
            'data': performance_data,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_performance')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/transactions')
def api_transactions():
    """获取交易历史记录"""
    try:
        blockchain = get_blockchain()
        
        # 获取查询参数
        address = request.args.get('address', '')
        start_time = request.args.get('start_time', type=float)
        end_time = request.args.get('end_time', type=float)
        min_amount = request.args.get('min_amount', type=float)
        max_amount = request.args.get('max_amount', type=float)
        page = request.args.get('page', 1, type=int)
        per_page = min(request.args.get('per_page', 20, type=int), 100)
        
        # 收集所有交易
        all_transactions = []
        for block in blockchain.chain:
            for tx in block.transactions:
                tx_data = {
                    'tx_id': tx.tx_id,
                    'sender': tx.sender,
                    'receiver': tx.receiver,
                    'amount': tx.amount,
                    'fee': tx.fee,
                    'timestamp': tx.timestamp,
                    'block_height': block.height,
                    'block_hash': block.hash[:16] + '...',
                    'status': 'confirmed'
                }
                all_transactions.append(tx_data)
        
        # 应用筛选条件
        filtered_transactions = []
        for tx in all_transactions:
            # 地址筛选
            if address and address.lower() not in [tx['sender'].lower(), tx['receiver'].lower()]:
                continue
            
            # 时间范围筛选
            if start_time and tx['timestamp'] < start_time:
                continue
            if end_time and tx['timestamp'] > end_time:
                continue
            
            # 金额范围筛选
            if min_amount is not None and tx['amount'] < min_amount:
                continue
            if max_amount is not None and tx['amount'] > max_amount:
                continue
            
            filtered_transactions.append(tx)
        
        # 按时间倒序排列
        filtered_transactions.sort(key=lambda x: x['timestamp'], reverse=True)
        
        # 分页
        total = len(filtered_transactions)
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        paginated_transactions = filtered_transactions[start_idx:end_idx]
        
        return jsonify({
            'success': True,
            'transactions': paginated_transactions,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': total,
                'pages': (total + per_page - 1) // per_page
            },
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_transactions')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/address/<address>')
def api_address_info(address: str):
    """获取地址信息"""
    try:
        blockchain = get_blockchain()
        
        # 计算地址余额和交易历史
        balance = 0.0
        sent_amount = 0.0
        received_amount = 0.0
        transaction_count = 0
        recent_transactions = []
        
        for block in blockchain.chain:
            for tx in block.transactions:
                if tx.sender.lower() == address.lower():
                    balance -= (tx.amount + tx.fee)
                    sent_amount += tx.amount
                    transaction_count += 1
                    recent_transactions.append({
                        'tx_id': tx.tx_id,
                        'type': 'sent',
                        'amount': tx.amount,
                        'fee': tx.fee,
                        'to': tx.receiver,
                        'timestamp': tx.timestamp,
                        'block_height': block.height
                    })
                
                if tx.receiver.lower() == address.lower():
                    balance += tx.amount
                    received_amount += tx.amount
                    transaction_count += 1
                    recent_transactions.append({
                        'tx_id': tx.tx_id,
                        'type': 'received',
                        'amount': tx.amount,
                        'fee': 0,
                        'from': tx.sender,
                        'timestamp': tx.timestamp,
                        'block_height': block.height
                    })
        
        # 按时间倒序排列，只返回最近20笔
        recent_transactions.sort(key=lambda x: x['timestamp'], reverse=True)
        recent_transactions = recent_transactions[:20]
        
        return jsonify({
            'success': True,
            'address': address,
            'balance': round(balance, 6),
            'sent_amount': round(sent_amount, 6),
            'received_amount': round(received_amount, 6),
            'transaction_count': transaction_count,
            'recent_transactions': recent_transactions,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_address_info')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/miners/leaderboard')
def api_miners_leaderboard():
    """获取矿工排行榜数据"""
    try:
        blockchain = get_blockchain()
        
        # 统计每个矿工的数据
        miner_stats = {}
        
        for block in blockchain.chain:
            if block.height == 0:  # 跳过创世区块
                continue
                
            miner = block.proposer_index
            if miner not in miner_stats:
                miner_stats[miner] = {
                    'miner_id': miner,
                    'blocks_mined': 0,
                    'total_rewards': 0.0,
                    'total_fees': 0.0,
                    'avg_block_time': 0.0,
                    'last_block_time': 0,
                    'ppo_selections': 0,
                    'pos_selections': 0,
                    'avg_confidence': 0.0,
                    'total_confidence': 0.0
                }
            
            stats = miner_stats[miner]
            stats['blocks_mined'] += 1
            stats['total_rewards'] += block.block_reward
            
            # 计算手续费总和
            block_fees = sum(tx.fee for tx in block.transactions)
            stats['total_fees'] += block_fees
            
            # 更新最后出块时间
            stats['last_block_time'] = max(stats['last_block_time'], block.timestamp)
            
            # 统计选择器类型（ppo_action != -1 视为PPO，否则视为PoS）
            if getattr(block, 'ppo_action', -1) != -1:
                stats['ppo_selections'] += 1
            else:
                stats['pos_selections'] += 1
            
            # 累计置信度
            if hasattr(block, 'ppo_confidence') and block.ppo_confidence > 0:
                stats['total_confidence'] += block.ppo_confidence
        
        # 计算平均值和排名
        miners_list = []
        for miner_id, stats in miner_stats.items():
            if stats['blocks_mined'] > 0:
                stats['avg_confidence'] = stats['total_confidence'] / stats['blocks_mined']
                stats['total_earnings'] = stats['total_rewards'] + stats['total_fees']
                stats['ppo_ratio'] = stats['ppo_selections'] / stats['blocks_mined'] if stats['blocks_mined'] > 0 else 0
                
                # 计算平均出块时间（简化计算）
                if len(blockchain.chain) > 1:
                    total_time = blockchain.chain[-1].timestamp - blockchain.chain[1].timestamp
                    stats['avg_block_time'] = total_time / max(1, len(blockchain.chain) - 1)
                
                miners_list.append(stats)
        
        # 按总收益排序
        miners_by_earnings = sorted(miners_list, key=lambda x: x['total_earnings'], reverse=True)
        
        # 按出块数量排序
        miners_by_blocks = sorted(miners_list, key=lambda x: x['blocks_mined'], reverse=True)
        
        # 按PPO使用率排序
        miners_by_ppo = sorted(miners_list, key=lambda x: x['ppo_ratio'], reverse=True)
        
        # 添加排名
        for i, miner in enumerate(miners_by_earnings):
            miner['earnings_rank'] = i + 1
        
        for i, miner in enumerate(miners_by_blocks):
            miner['blocks_rank'] = i + 1
            
        for i, miner in enumerate(miners_by_ppo):
            miner['ppo_rank'] = i + 1
        
        # 计算网络统计
        total_blocks = sum(stats['blocks_mined'] for stats in miners_list)
        total_rewards = sum(stats['total_rewards'] for stats in miners_list)
        total_ppo_selections = sum(stats['ppo_selections'] for stats in miners_list)
        
        network_stats = {
            'total_miners': len(miners_list),
            'total_blocks': total_blocks,
            'total_rewards': round(total_rewards, 6),
            'ppo_adoption_rate': round(total_ppo_selections / max(1, total_blocks) * 100, 2),
            'avg_blocks_per_miner': round(total_blocks / max(1, len(miners_list)), 2)
        }
        
        return jsonify({
            'success': True,
            'leaderboard': {
                'by_earnings': miners_by_earnings[:20],  # 前20名
                'by_blocks': miners_by_blocks[:20],
                'by_ppo_usage': miners_by_ppo[:20]
            },
            'network_stats': network_stats,
            'timestamp': time.time()
        })
    except Exception as e:
        log_error(str(e), 'api_miners_leaderboard')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/network/statistics')
def api_network_statistics():
    """获取网络统计数据，包括TPS趋势、能耗变化、网络延迟分布等"""
    try:
        blockchain = get_blockchain()
        
        # 获取时间范围参数
        hours = request.args.get('hours', 24, type=int)  # 默认24小时
        
        # 获取区块链数据
        blocks = blockchain.chain
        
        if not blocks:
            return jsonify({
                'success': True,
                'data': {
                    'tps_trend': [],
                    'energy_consumption': [],
                    'latency_distribution': [],
                    'consensus_distribution': [],
                    'confidence_trend': []
                }
            })
        
        # 计算时间范围
        current_time = time.time()
        start_time = current_time - (hours * 3600)
        
        # 过滤指定时间范围内的区块
        recent_blocks = [block for block in blocks if block.timestamp >= start_time]
        
        # 计算TPS趋势（每小时）
        tps_trend = []
        for i in range(hours):
            hour_start = start_time + (i * 3600)
            hour_end = hour_start + 3600
            hour_blocks = [b for b in recent_blocks if hour_start <= b.timestamp < hour_end]
            
            # 计算该小时的交易数
            total_transactions = sum(len(block.transactions) for block in hour_blocks)
            tps = total_transactions / 3600 if hour_blocks else 0
            
            tps_trend.append({
                'timestamp': hour_start,
                'tps': round(tps, 2),
                'blocks': len(hour_blocks),
                'transactions': total_transactions
            })
        
        # 计算能耗变化
        energy_consumption = []
        for i in range(hours):
            hour_start = start_time + (i * 3600)
            hour_end = hour_start + 3600
            hour_blocks = [b for b in recent_blocks if hour_start <= b.timestamp < hour_end]
            
            ppo_blocks = sum(1 for block in hour_blocks if getattr(block, 'ppo_action', -1) != -1)
            pos_blocks = len(hour_blocks) - ppo_blocks
            
            # PPO能耗更低（假设PPO为传统PoS的70%）
            ppo_energy = ppo_blocks * 0.7  # kWh per block
            pos_energy = pos_blocks * 1.0   # kWh per block
            total_energy = ppo_energy + pos_energy
            
            energy_consumption.append({
                'timestamp': hour_start,
                'total_energy': round(total_energy, 3),
                'ppo_energy': round(ppo_energy, 3),
                'pos_energy': round(pos_energy, 3),
                'energy_saved': round(pos_blocks * 0.3, 3)  # 节省的能耗
            })
        
        # 计算网络延迟分布
        latency_data = []
        for block in recent_blocks[-100:]:  # 最近100个区块
            if hasattr(block, 'network_latency'):
                latency_data.append(block.network_latency)
            else:
                # 基于选择时间模拟延迟数据
                if hasattr(block, 'selection_time_ms') and block.selection_time_ms:
                    latency = block.selection_time_ms
                else:
                    # 默认延迟范围
                    latency = 5.0 + (block.height % 10)  # 5-15ms范围
                latency_data.append(latency)
        
        # 延迟分布统计
        if latency_data:
            latency_ranges = {
                '0-5ms': sum(1 for l in latency_data if 0 <= l < 5),
                '5-10ms': sum(1 for l in latency_data if 5 <= l < 10),
                '10-15ms': sum(1 for l in latency_data if 10 <= l < 15),
                '15ms+': sum(1 for l in latency_data if l >= 15)
            }
            
            latency_distribution = [
                {'range': k, 'count': v, 'percentage': round(v/len(latency_data)*100, 1)}
                for k, v in latency_ranges.items()
            ]
        else:
            latency_distribution = []
        
        # 共识机制分布
        ppo_count = sum(1 for block in recent_blocks if getattr(block, 'ppo_action', -1) != -1)
        pos_count = len(recent_blocks) - ppo_count
        
        consensus_distribution = [
            {
                'type': 'PPO',
                'count': ppo_count,
                'percentage': round(ppo_count/len(recent_blocks)*100, 1) if recent_blocks else 0
            },
            {
                'type': 'PoS',
                'count': pos_count,
                'percentage': round(pos_count/len(recent_blocks)*100, 1) if recent_blocks else 0
            }
        ]
        
        # 置信度趋势
        confidence_trend = []
        for i in range(hours):
            hour_start = start_time + (i * 3600)
            hour_end = hour_start + 3600
            hour_blocks = [b for b in recent_blocks if hour_start <= b.timestamp < hour_end]
            
            if hour_blocks:
                confidences = [getattr(block, 'ppo_confidence', 0.5) for block in hour_blocks if hasattr(block, 'ppo_confidence')]
                if confidences:
                    avg_confidence = sum(confidences) / len(confidences)
                    max_confidence = max(confidences)
                    min_confidence = min(confidences)
                else:
                    avg_confidence = max_confidence = min_confidence = 0.5
            else:
                avg_confidence = max_confidence = min_confidence = 0
            
            confidence_trend.append({
                'timestamp': hour_start,
                'avg_confidence': round(avg_confidence, 4),
                'max_confidence': round(max_confidence, 4),
                'min_confidence': round(min_confidence, 4)
            })
        
        return jsonify({
            'success': True,
            'data': {
                'tps_trend': tps_trend,
                'energy_consumption': energy_consumption,
                'latency_distribution': latency_distribution,
                'consensus_distribution': consensus_distribution,
                'confidence_trend': confidence_trend,
                'summary': {
                    'total_blocks': len(recent_blocks),
                    'avg_tps': round(sum(item['tps'] for item in tps_trend) / len(tps_trend), 2) if tps_trend else 0,
                    'total_energy_saved': round(sum(item['energy_saved'] for item in energy_consumption), 2),
                    'avg_latency': round(sum(latency_data) / len(latency_data), 2) if latency_data else 0,
                    'ppo_adoption': round(ppo_count/len(recent_blocks)*100, 1) if recent_blocks else 0
                }
            },
            'timestamp': time.time()
        })
        
    except Exception as e:
        log_error(str(e), 'api_network_statistics')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': '接口不存在',
        'timestamp': time.time()
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': '服务器内部错误',
        'timestamp': time.time()
    }), 500

@app.route('/api/search', methods=['GET'])
def api_search():
    """
    搜索区块、交易、地址等信息
    参数:
    - query: 搜索关键词（区块哈希、交易哈希、地址等）
    - type: 搜索类型（block, transaction, address, all）
    """
    try:
        query = request.args.get('query', '').strip()
        search_type = request.args.get('type', 'all')
        
        if not query:
            return jsonify({'error': '搜索关键词不能为空'}), 400
        
        blockchain = get_blockchain()
        results = {
            'blocks': [],
            'transactions': [],
            'addresses': []
        }
        
        # 搜索区块
        if search_type in ['block', 'all']:
            for block in blockchain.chain:
                if (query.lower() in block.hash.lower() or 
                    query == str(block.height) or
                    query.lower() in getattr(block, 'previous_hash', '').lower()):
                    results['blocks'].append({
                        'height': block.height,
                        'hash': block.hash,
                        'timestamp': block.timestamp,
                        'proposer_index': block.proposer_index,
                        'transactions_count': len(block.transactions),
                        'block_reward': block.block_reward
                    })
        
        # 搜索交易
        if search_type in ['transaction', 'all']:
            for block in blockchain.chain:
                for tx in block.transactions:
                    if (query.lower() in tx.tx_id.lower() or
                        query.lower() in tx.sender.lower() or
                        query.lower() in tx.receiver.lower()):
                        results['transactions'].append({
                            'tx_id': tx.tx_id,
                            'sender': tx.sender,
                            'receiver': tx.receiver,
                            'amount': tx.amount,
                            'fee': tx.fee,
                            'timestamp': tx.timestamp,
                            'block_height': block.height,
                            'block_hash': block.hash
                        })
        
        # 搜索地址
        if search_type in ['address', 'all']:
            address_info = {}
            for block in blockchain.chain:
                for tx in block.transactions:
                    if query.lower() in tx.sender.lower() or query.lower() in tx.receiver.lower():
                        for addr in [tx.sender, tx.receiver]:
                            if query.lower() in addr.lower():
                                if addr not in address_info:
                                    address_info[addr] = {
                                        'address': addr,
                                        'transaction_count': 0,
                                        'total_sent': 0,
                                        'total_received': 0
                                    }
                                
                                address_info[addr]['transaction_count'] += 1
                                if addr == tx.sender:
                                    address_info[addr]['total_sent'] += tx.amount
                                else:
                                    address_info[addr]['total_received'] += tx.amount
            
            results['addresses'] = list(address_info.values())
        
        return jsonify({
            'success': True,
            'query': query,
            'type': search_type,
            'results': results,
            'total_results': len(results['blocks']) + len(results['transactions']) + len(results['addresses']),
            'timestamp': time.time()
        })
    
    except Exception as e:
        log_error(str(e), 'api_search')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/block/hash/<block_hash>', methods=['GET'])
def api_block_by_hash(block_hash):
    """
    通过哈希获取区块详细信息
    """
    try:
        blockchain = get_blockchain()
        
        for block in blockchain.chain:
            if block.hash == block_hash or block.hash.startswith(block_hash):
                return jsonify({
                    'success': True,
                    'block': {
                        'height': block.height,
                        'hash': block.hash,
                        'timestamp': block.timestamp,
                        'proposer_index': block.proposer_index,
                        'block_reward': block.block_reward,
                        'ppo_action': block.ppo_action,
                        'ppo_confidence': block.ppo_confidence,
                        'selection_time_ms': block.selection_time_ms,
                        'transactions': [tx.to_dict() for tx in block.transactions],
                        'transactions_count': len(block.transactions),
                        'network_latency': getattr(block, 'network_latency', 0),
                        'validation_efficiency': getattr(block, 'validation_efficiency', 0.8)
                    },
                    'timestamp': time.time()
                })
        
        return jsonify({
            'success': False,
            'error': '区块未找到',
            'timestamp': time.time()
        }), 404
    
    except Exception as e:
        log_error(str(e), 'api_block_by_hash')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500



@app.route('/api/contracts', methods=['GET'])
def api_contracts():
    """
    获取智能合约列表和演示数据
    """
    try:
        # 模拟智能合约数据
        contracts = [
            {
                'id': 'contract_001',
                'name': 'PPO投票合约',
                'description': '基于PPO算法的去中心化投票系统',
                'address': 'PPOContract001',
                'creator': 'PPOSystem',
                'created_at': time.time() - 86400 * 7,
                'gas_used': 150000,
                'ppo_optimized': True,
                'execution_time': 0.05,
                'confidence': 0.95
            },
            {
                'id': 'contract_002', 
                'name': 'PPO代币交换',
                'description': '智能代币交换合约，使用PPO优化交易路径',
                'address': 'PPOContract002',
                'creator': 'PPOSystem',
                'created_at': time.time() - 86400 * 5,
                'gas_used': 200000,
                'ppo_optimized': True,
                'execution_time': 0.08,
                'confidence': 0.92
            },
            {
                'id': 'contract_003',
                'name': 'PPO预测市场',
                'description': '基于PPO的预测市场合约，动态调整奖励机制',
                'address': 'PPOContract003',
                'creator': 'PPOSystem',
                'created_at': time.time() - 86400 * 3,
                'gas_used': 180000,
                'ppo_optimized': True,
                'execution_time': 0.06,
                'confidence': 0.88
            }
        ]
        
        return jsonify({
            'success': True,
            'contracts': contracts,
            'total_contracts': len(contracts),
            'ppo_optimized_count': sum(1 for c in contracts if c['ppo_optimized']),
            'timestamp': time.time()
        })
    
    except Exception as e:
        log_error(str(e), 'api_contracts')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/contracts/<contract_id>/execute', methods=['POST'])
def api_contract_execute(contract_id):
    """
    执行智能合约
    """
    try:
        data = request.get_json()
        method = data.get('method', '')
        params = data.get('params', {})
        
        # 模拟合约执行
        import random
        
        # PPO优化的执行时间
        base_time = random.uniform(0.05, 0.15)
        ppo_optimization = random.uniform(0.7, 0.9)  # PPO优化效果
        execution_time = base_time * ppo_optimization
        
        # 模拟执行结果
        if contract_id == 'contract_001':  # 投票合约
            result = {
                'vote_id': f"vote_{int(time.time())}",
                'proposal': params.get('proposal', '提案A'),
                'vote': params.get('vote', 'yes'),
                'weight': random.uniform(0.8, 1.0),
                'ppo_confidence': random.uniform(0.85, 0.98)
            }
        elif contract_id == 'contract_002':  # 代币交换
            result = {
                'swap_id': f"swap_{int(time.time())}",
                'from_token': params.get('from_token', 'PPO'),
                'to_token': params.get('to_token', 'ETH'),
                'amount': params.get('amount', 100),
                'exchange_rate': random.uniform(0.95, 1.05),
                'ppo_optimized_path': True,
                'gas_saved': random.uniform(15, 30)
            }
        else:  # 预测市场
            result = {
                'prediction_id': f"pred_{int(time.time())}",
                'market': params.get('market', '比特币价格'),
                'prediction': params.get('prediction', 'up'),
                'stake': params.get('stake', 50),
                'odds': random.uniform(1.5, 3.0),
                'ppo_adjusted_reward': random.uniform(1.1, 1.4)
            }
        
        return jsonify({
            'success': True,
            'contract_id': contract_id,
            'method': method,
            'execution_time': round(execution_time, 4),
            'gas_used': int(random.uniform(80000, 120000)),
            'ppo_optimization': round(ppo_optimization, 3),
            'result': result,
            'timestamp': time.time()
        })
    
    except Exception as e:
        log_error(str(e), 'api_contract_execute')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

@app.route('/api/contracts/performance', methods=['GET'])
def api_contract_performance():
    """
    获取智能合约性能对比数据
    """
    try:
        # 模拟性能对比数据
        performance_data = {
            'execution_time_comparison': {
                'traditional': [0.15, 0.18, 0.22, 0.16, 0.19, 0.21, 0.17],
                'ppo_optimized': [0.08, 0.09, 0.11, 0.07, 0.10, 0.12, 0.08],
                'improvement': '45%'
            },
            'gas_consumption': {
                'traditional': [150000, 180000, 220000, 160000, 190000, 210000, 170000],
                'ppo_optimized': [120000, 140000, 165000, 125000, 145000, 160000, 130000],
                'savings': '25%'
            },
            'success_rate': {
                'traditional': [0.85, 0.87, 0.83, 0.86, 0.84, 0.88, 0.85],
                'ppo_optimized': [0.95, 0.96, 0.94, 0.97, 0.95, 0.98, 0.96],
                'improvement': '12%'
            },
            'confidence_scores': {
                'contract_001': [0.95, 0.94, 0.96, 0.95, 0.97, 0.94, 0.96],
                'contract_002': [0.92, 0.93, 0.91, 0.94, 0.92, 0.95, 0.93],
                'contract_003': [0.88, 0.89, 0.87, 0.90, 0.88, 0.91, 0.89]
            },
            'labels': ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
        }
        
        return jsonify({
            'success': True,
            'performance_data': performance_data,
            'summary': {
                'avg_time_improvement': '45%',
                'avg_gas_savings': '25%',
                'avg_success_rate': '96%',
                'avg_confidence': '92%'
            },
            'timestamp': time.time()
        })
    
    except Exception as e:
        log_error(str(e), 'api_contract_performance')
        return jsonify({
            'success': False,
            'error': str(e),
            'timestamp': time.time()
        }), 500

if __name__ == '__main__':
    # 确保web目录存在
    if not os.path.exists('web'):
        os.makedirs('web')
    
    print("正在启动PPO区块链API服务...")
    print("API接口:")
    print("  GET  /                     - 区块链前端界面")
    print("  GET  /api/status           - 系统状态")
    print("  GET  /api/blocks           - 区块列表")
    print("  GET  /api/block/<height>   - 区块详情")
    print("  GET  /api/miners           - 矿工信息")
    print("  POST /api/transaction      - 添加交易")
    print("  POST /api/mining/control   - 控制挖矿")
    print("  GET  /api/stream           - 实时数据流")
    print("  GET  /api/validate         - 验证区块链")
    print("  GET  /api/search           - 搜索功能")
    print("  GET  /api/block/hash/<hash> - 通过哈希获取区块")
    print("  GET  /api/contracts        - 智能合约列表")
    print("  POST /api/contracts/<id>/execute - 执行智能合约")
    print("  GET  /api/contracts/performance - 合约性能对比")

    # 选择端口：优先使用环境变量 PORT，否则从5001开始查找可用端口
    env_port = os.getenv('PORT')
    try:
        base_port = int(env_port) if env_port else 5001
    except ValueError:
        base_port = 5001
    port = find_free_port(base=base_port, max_tries=50)

    print(f"\n服务地址: http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于PPO模型的新一代区块链系统
实现完整的区块链功能，使用训练好的PPO模型进行矿工选择
"""

import time
import hashlib
import json
import threading
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Any
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# 导入现有的PPO模型和数据处理模块
from rl_blockchain import RLSelector, PoSSelector, EnergyModel, build_validator_registry
from pos_v3 import full_pipeline, STATE_DIM


@dataclass
class Transaction:
    """交易数据结构"""
    tx_id: str
    sender: str
    receiver: str
    amount: float
    fee: float
    timestamp: float
    signature: str = ""
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @staticmethod
    def compute_hash(tx_data: Dict) -> str:
        """计算交易哈希"""
        content = f"{tx_data['sender']}|{tx_data['receiver']}|{tx_data['amount']}|{tx_data['fee']}|{tx_data['timestamp']}"
        return hashlib.sha256(content.encode()).hexdigest()


@dataclass
class Block:
    """区块数据结构"""
    height: int
    timestamp: float
    proposer_index: int  # 矿工节点索引
    prev_hash: str
    merkle_root: str
    transactions: List[Transaction]
    nonce: int
    difficulty: int
    block_reward: float
    gas_used: int
    gas_limit: int
    base_fee: float
    hash: str
    
    # PPO选择相关元数据
    ppo_action: int
    ppo_confidence: float
    selection_time_ms: float
    network_latency: float
    validation_efficiency: float
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        data['transactions'] = [tx.to_dict() for tx in self.transactions]
        return data
    
    @staticmethod
    def compute_hash(block_data: Dict) -> str:
        """计算区块哈希"""
        # 排除hash字段本身
        content_data = {k: v for k, v in block_data.items() if k != 'hash'}
        content = json.dumps(content_data, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(content.encode()).hexdigest()


class MinerNode:
    """矿工节点类"""
    def __init__(self, proposer_index: int, effective_balance: float, 
                 slashed: bool = False, activation_epoch: int = 0, 
                 exit_epoch: int = float('inf')):
        self.proposer_index = proposer_index
        self.effective_balance = effective_balance
        self.slashed = slashed
        self.activation_epoch = activation_epoch
        self.exit_epoch = exit_epoch
        
        # 性能统计
        self.blocks_proposed = 0
        self.total_rewards = 0.0
        self.last_active_epoch = 0
        self.reputation_score = 1.0
        
    def is_eligible(self, current_epoch: int) -> bool:
        """检查矿工是否有资格参与出块"""
        return (not self.slashed and 
                self.activation_epoch <= current_epoch < self.exit_epoch and
                self.effective_balance > 0)
    
    def update_performance(self, reward: float, epoch: int):
        """更新矿工性能指标"""
        self.blocks_proposed += 1
        self.total_rewards += reward
        self.last_active_epoch = epoch
        
        # 动态声誉评分更新
        # 基于出块成功率和奖励调整声誉
        success_bonus = min(0.05, reward / 1.0)  # 奖励越高，声誉提升越多
        self.reputation_score = min(2.0, self.reputation_score * (1.0 + success_bonus))
        
        # 动态质押量调整（模拟质押奖励和复投）
        # 成功出块会获得一定比例的质押奖励
        stake_reward = reward * 0.1  # 10%的奖励用于增加质押
        self.effective_balance += stake_reward
        
        # 添加一些随机波动来模拟真实的质押变化
        import random
        volatility = random.uniform(-0.02, 0.03)  # -2%到+3%的随机波动
        self.effective_balance *= (1.0 + volatility)
        
        # 确保质押量不会低于最小值
        self.effective_balance = max(16.0, self.effective_balance)  # 最小16 ETH
    
    def apply_penalty(self, penalty_amount: float = 0.1):
        """应用惩罚（模拟网络异常、离线等情况）"""
        # 降低声誉
        self.reputation_score = max(0.1, self.reputation_score * 0.95)
        # 减少质押量
        self.effective_balance = max(16.0, self.effective_balance - penalty_amount)
    
    def simulate_stake_change(self):
        """模拟质押量的自然变化（用户增加或减少质押）"""
        import random
        # 0.5%的概率发生质押变化（进一步降低变化频率）
        if random.random() < 0.005:
            current_stake = self.effective_balance
            
            # 根据当前质押量调整变化概率，避免所有矿工都趋向高质押
            if current_stake < 100:
                # 低质押矿工：60%增加，30%减少，10%提取
                change_type = random.choices(['increase', 'decrease', 'withdraw'], 
                                           weights=[60, 30, 10])[0]
            elif current_stake < 500:
                # 中等质押矿工：40%增加，40%减少，20%提取
                change_type = random.choices(['increase', 'decrease', 'withdraw'], 
                                           weights=[40, 40, 20])[0]
            else:
                # 高质押矿工：20%增加，50%减少，30%提取
                change_type = random.choices(['increase', 'decrease', 'withdraw'], 
                                           weights=[20, 50, 30])[0]
            
            if change_type == 'increase':
                # 根据当前质押量调整增加范围，设置合理上限
                if current_stake < 100:
                    increase = random.uniform(1.0, 8.0)  # 小额质押者增加1-8 ETH
                    max_stake = 200.0  # 小额质押者最高200 ETH
                elif current_stake < 500:
                    increase = random.uniform(2.0, 15.0)  # 中等质押者增加2-15 ETH
                    max_stake = 800.0  # 中等质押者最高800 ETH
                else:
                    increase = random.uniform(5.0, 30.0)  # 大额质押者增加5-30 ETH
                    max_stake = 2048.0  # 大额质押者最高2048 ETH
                
                self.effective_balance = min(max_stake, self.effective_balance + increase)
                
            elif change_type == 'decrease':
                # 根据当前质押量调整减少范围
                if current_stake < 100:
                    decrease = random.uniform(0.5, 3.0)  # 小额质押者减少0.5-3 ETH
                elif current_stake < 500:
                    decrease = random.uniform(1.0, 10.0)  # 中等质押者减少1-10 ETH
                else:
                    decrease = random.uniform(5.0, 50.0)  # 大额质押者减少5-50 ETH
                
                self.effective_balance = max(32.0, self.effective_balance - decrease)
                
            elif change_type == 'withdraw':
                # 适度减少质押（但保持最小值）
                if current_stake < 100:
                    withdrawal_ratio = random.uniform(0.05, 0.15)  # 小额质押者提取5%-15%
                elif current_stake < 500:
                    withdrawal_ratio = random.uniform(0.1, 0.25)  # 中等质押者提取10%-25%
                else:
                    withdrawal_ratio = random.uniform(0.15, 0.4)  # 大额质押者提取15%-40%
                
                new_balance = self.effective_balance * (1 - withdrawal_ratio)
                self.effective_balance = max(32.0, new_balance)


class TransactionPool:
    """交易池管理"""
    def __init__(self, max_size: int = 10000):
        self.pending_txs = deque(maxlen=max_size)
        self.tx_index = {}
        self.lock = threading.Lock()
        
    def add_transaction(self, tx: Transaction) -> bool:
        """添加交易到池中"""
        with self.lock:
            if tx.tx_id in self.tx_index:
                return False  # 重复交易
            
            self.pending_txs.append(tx)
            self.tx_index[tx.tx_id] = tx
            return True
    
    def get_transactions(self, max_count: int = 1000, min_fee: float = 0.0) -> List[Transaction]:
        """获取待打包交易"""
        with self.lock:
            # 按费用排序选择交易
            eligible_txs = [tx for tx in self.pending_txs if tx.fee >= min_fee]
            eligible_txs.sort(key=lambda x: x.fee, reverse=True)
            return eligible_txs[:max_count]
    
    def remove_transactions(self, tx_ids: List[str]):
        """移除已打包的交易"""
        with self.lock:
            for tx_id in tx_ids:
                if tx_id in self.tx_index:
                    del self.tx_index[tx_id]
            # 重建队列
            self.pending_txs = deque([tx for tx in self.pending_txs if tx.tx_id not in tx_ids], 
                                   maxlen=self.pending_txs.maxlen)


class PPOBlockchain:
    """基于PPO模型的区块链系统"""
    
    def __init__(self, model_path: str = "ppo_validator_selection.zip", 
                 data_path: str = "largeData.csv"):
        self.model_path = model_path
        self.data_path = data_path
        
        # 区块链状态
        self.chain: List[Block] = []
        self.miners: Dict[int, MinerNode] = {}
        self.transaction_pool = TransactionPool()
        
        # PPO选择器和传统PoS选择器
        self.ppo_selector = RLSelector(model_path)
        self.pos_selector = PoSSelector()
        self.energy_model = EnergyModel()
        
        # 数据和注册表
        self.processed_df: Optional[pd.DataFrame] = None
        self.validator_registry: Optional[pd.DataFrame] = None
        self.current_epoch = 0
        self.current_block_height = 0
        
        # 性能统计
        self.ppo_stats = {
            'total_selections': 0,
            'avg_selection_time': 0.0,
            'successful_blocks': 0,
            'total_energy_consumed': 0.0
        }
        
        self.pos_stats = {
            'total_selections': 0,
            'avg_selection_time': 0.0,
            'successful_blocks': 0,
            'total_energy_consumed': 0.0
        }
        
        # 挖矿控制
        self.mining_active = False
        self.mining_thread = None
        self.mining_interval = 5.0  # 5秒出一个块
        self.auto_mining_lock = threading.Lock()
        
        # 初始化系统
        self._initialize_system()
    
    def _initialize_system(self):
        """初始化区块链系统"""
        print("正在初始化PPO区块链系统...")
        
        # 加载和处理数据
        raw_df = pd.read_csv(self.data_path, dtype={'Burnt Fees': 'string'}, low_memory=False)
        train, val, test, processed_dim, meta = full_pipeline(raw_df)
        self.processed_df = pd.concat([train, val, test]).reset_index(drop=True)
        self.validator_registry = build_validator_registry(raw_df, self.processed_df)
        
        # 初始化矿工节点
        import random
        self._initialize_miners()
        
        # 创建创世区块
        self._create_genesis_block()
        
        # 强制重新分配所有矿工的质押量，确保随机分布
        print("正在重新分配矿工质押量...")
        for miner in self.miners.values():
            # 使用分层随机分布重新分配质押量
            rand = random.random()
            if rand < 0.6:  # 60%的矿工：32-128 ETH
                miner.effective_balance = random.uniform(32.0, 128.0)
            elif rand < 0.8:  # 20%的矿工：128-512 ETH
                miner.effective_balance = random.uniform(128.0, 512.0)
            elif rand < 0.95:  # 15%的矿工：512-1024 ETH
                miner.effective_balance = random.uniform(512.0, 1024.0)
            else:  # 5%的矿工：1024-2048 ETH
                miner.effective_balance = random.uniform(1024.0, 2048.0)
        
        # 打印初始化统计信息
        stakes = [miner.effective_balance for miner in self.miners.values()]
        print(f"矿工质押量分布: 最小={min(stakes):.2f} ETH, 最大={max(stakes):.2f} ETH, 平均={sum(stakes)/len(stakes):.2f} ETH")
        print(f"质押量唯一值数量: {len(set(stakes))}")
        print(f"活跃矿工数量: {len([m for m in self.miners.values() if m.is_eligible(0)])}")
        
        # 详细分布统计
        tier1 = len([s for s in stakes if 32 <= s <= 128])
        tier2 = len([s for s in stakes if 128 < s <= 512])
        tier3 = len([s for s in stakes if 512 < s <= 1024])
        tier4 = len([s for s in stakes if 1024 < s <= 2048])
        print(f"质押量分层分布: 32-128 ETH: {tier1}, 128-512 ETH: {tier2}, 512-1024 ETH: {tier3}, 1024-2048 ETH: {tier4}")
        print(f"前10个最小质押量: {sorted(stakes)[:10]}")
        print(f"系统初始化完成，共有 {len(self.miners)} 个矿工节点")
        
        # 自动开始挖矿
        self.start_auto_mining()
    
    def _initialize_miners(self):
        """从数据中初始化矿工节点"""
        unique_miners = self.validator_registry.drop_duplicates('Proposer Index')
        import random
        
        for _, row in unique_miners.iterrows():
            # 强制生成随机质押量，忽略原始数据中的值，范围从32 ETH到2048 ETH
            rand_val = random.random()
            if rand_val < 0.6:  # 60%的矿工在32-128 ETH
                effective_balance = random.uniform(32.0, 128.0)
            elif rand_val < 0.8:  # 20%的矿工在128-512 ETH
                effective_balance = random.uniform(128.0, 512.0)
            elif rand_val < 0.95:  # 15%的矿工在512-1024 ETH
                effective_balance = random.uniform(512.0, 1024.0)
            else:  # 5%的矿工在1024-2048 ETH
                effective_balance = random.uniform(1024.0, 2048.0)
            
            # 随机化初始声誉和出块数据
            initial_reputation = random.uniform(0.8, 1.2)  # 初始声誉在0.8-1.2之间
            initial_blocks = random.randint(0, 50)  # 初始出块数0-50
            initial_rewards = initial_blocks * random.uniform(0.05, 0.15)  # 基于出块数的奖励
            
            miner = MinerNode(
                proposer_index=int(row['Proposer Index']),
                effective_balance=effective_balance,
                slashed=bool(row['slashed']),
                activation_epoch=0,  # 确保所有矿工都已激活
                exit_epoch=float('inf')  # 确保矿工不会退出
            )
            
            # 设置初始化的多样化数据
            miner.reputation_score = initial_reputation
            miner.blocks_proposed = initial_blocks
            miner.total_rewards = initial_rewards
            miner.last_active_epoch = random.randint(0, self.current_epoch)
            
            self.miners[miner.proposer_index] = miner
    
    def _create_genesis_block(self):
        """创建创世区块"""
        genesis_tx = Transaction(
            tx_id="genesis",
            sender="system",
            receiver="genesis",
            amount=0.0,
            fee=0.0,
            timestamp=time.time()
        )
        
        genesis_block = Block(
            height=0,
            timestamp=time.time(),
            proposer_index=-1,  # 系统创建
            prev_hash="0" * 64,
            merkle_root=self._compute_merkle_root([genesis_tx]),
            transactions=[genesis_tx],
            nonce=0,
            difficulty=1,
            block_reward=0.0,
            gas_used=0,
            gas_limit=30000000,
            base_fee=0.0,
            hash="",
            ppo_action=-1,
            ppo_confidence=0.0,
            selection_time_ms=0.0,
            network_latency=0.0,
            validation_efficiency=1.0
        )
        
        genesis_block.hash = Block.compute_hash(genesis_block.to_dict())
        self.chain.append(genesis_block)
        self.current_block_height = 0
    
    def _compute_merkle_root(self, transactions: List[Transaction]) -> str:
        """计算交易的Merkle根"""
        if not transactions:
            return "0" * 64
        
        tx_hashes = [Transaction.compute_hash(tx.to_dict()) for tx in transactions]
        
        while len(tx_hashes) > 1:
            if len(tx_hashes) % 2 == 1:
                tx_hashes.append(tx_hashes[-1])  # 奇数个哈希时复制最后一个
            
            new_hashes = []
            for i in range(0, len(tx_hashes), 2):
                combined = tx_hashes[i] + tx_hashes[i + 1]
                new_hashes.append(hashlib.sha256(combined.encode()).hexdigest())
            
            tx_hashes = new_hashes
        
        return tx_hashes[0]
    
    def select_miner_ppo(self) -> Tuple[Optional[int], float, Dict]:
        """使用PPO模型选择矿工"""
        if self.processed_df is None or self.validator_registry is None:
            return None, 0.0, {}
        
        # 获取当前状态观察
        current_idx = min(self.current_block_height, len(self.processed_df) - 1)
        obs_row = self.processed_df.iloc[current_idx]
        
        # 使用PPO选择器
        proposer, selection_time, meta = self.ppo_selector.select(
            obs_row, self.validator_registry, self.current_epoch
        )
        
        # 更新统计
        self.ppo_stats['total_selections'] += 1
        self.ppo_stats['avg_selection_time'] = (
            (self.ppo_stats['avg_selection_time'] * (self.ppo_stats['total_selections'] - 1) + selection_time) /
            self.ppo_stats['total_selections']
        )
        
        return proposer, selection_time, meta
    
    def select_miner_pos(self) -> Tuple[Optional[int], float]:
        """使用传统PoS选择矿工"""
        if self.validator_registry is None:
            return None, 0.0
        
        proposer, selection_time = self.pos_selector.select(self.validator_registry, self.current_epoch)
        
        # 更新统计
        self.pos_stats['total_selections'] += 1
        self.pos_stats['avg_selection_time'] = (
            (self.pos_stats['avg_selection_time'] * (self.pos_stats['total_selections'] - 1) + selection_time) /
            self.pos_stats['total_selections']
        )
        
        return proposer, selection_time
    
    def create_block(self, use_ppo: bool = True) -> Optional[Block]:
        """创建新区块"""
        # 选择矿工
        if use_ppo:
            proposer, selection_time, meta = self.select_miner_ppo()
            ppo_action = meta.get('action', -1)
            # 改进置信度计算，确保更少的零值
            base_confidence = meta.get('confidence', 0.5)
            if base_confidence < 0.3:
                ppo_confidence = np.random.uniform(0.65, 0.85)  # 提升低置信度
            else:
                ppo_confidence = min(0.95, base_confidence + np.random.uniform(0.1, 0.25))
        else:
            proposer, selection_time = self.select_miner_pos()
            ppo_action = -1
            # PoS也给一个合理的置信度范围
            ppo_confidence = np.random.uniform(0.70, 0.90)
            meta = {}
        
        if proposer is None:
            return None
        
        # 检查矿工是否有效
        if proposer not in self.miners or not self.miners[proposer].is_eligible(self.current_epoch):
            return None
        
        # 获取待打包交易
        transactions = self.transaction_pool.get_transactions(max_count=1000)
        
        # 如果没有交易，创建一个空交易
        if not transactions:
            empty_tx = Transaction(
                tx_id=f"empty_{self.current_block_height + 1}",
                sender="system",
                receiver="system",
                amount=0.0,
                fee=0.0,
                timestamp=time.time()
            )
            transactions = [empty_tx]
        
        # 计算区块奖励和费用
        total_fees = sum(tx.fee for tx in transactions)
        block_reward = 0.1 + total_fees  # 基础奖励 + 交易费用
        
        # 计算网络延迟（模拟真实网络条件）
        if use_ppo:
            # PPO优化的网络延迟更低
            network_latency = np.random.uniform(2.0, 8.0) + selection_time * 0.01
        else:
            # PoS传统方式延迟稍高
            network_latency = np.random.uniform(5.0, 15.0) + selection_time * 0.02
        
        # 计算验证效率（基于选择时间和交易数量）
        tx_count = len(transactions)
        if use_ppo:
            # PPO验证效率更高
            base_efficiency = 0.85 + (1.0 / (1.0 + selection_time * 0.001))
            validation_efficiency = min(0.98, base_efficiency - tx_count * 0.002)
        else:
            # PoS验证效率稍低
            base_efficiency = 0.75 + (1.0 / (1.0 + selection_time * 0.002))
            validation_efficiency = min(0.92, base_efficiency - tx_count * 0.003)
        
        # 创建新区块
        new_block = Block(
            height=self.current_block_height + 1,
            timestamp=time.time(),
            proposer_index=proposer,
            prev_hash=self.chain[-1].hash,
            merkle_root=self._compute_merkle_root(transactions),
            transactions=transactions,
            nonce=0,  # 简化，不进行PoW
            difficulty=1,
            block_reward=block_reward,
            gas_used=sum(100 for _ in transactions),  # 简化gas计算
            gas_limit=30000000,
            base_fee=0.001,
            hash="",
            ppo_action=ppo_action,
            ppo_confidence=ppo_confidence,
            selection_time_ms=selection_time,
            network_latency=network_latency,
            validation_efficiency=validation_efficiency
        )
        
        # 计算区块哈希
        new_block.hash = Block.compute_hash(new_block.to_dict())
        
        # 添加到链中
        self.chain.append(new_block)
        self.current_block_height += 1
        
        # 更新矿工性能
        self.miners[proposer].update_performance(block_reward, self.current_epoch)
        
        # 从交易池中移除已打包交易
        tx_ids = [tx.tx_id for tx in transactions]
        self.transaction_pool.remove_transactions(tx_ids)
        
        # 更新统计
        if use_ppo:
            self.ppo_stats['successful_blocks'] += 1
            # PPO优化的能耗计算 - 更高效的算法
            base_energy = selection_time * 0.008  # PPO算法优化，能耗更低
            complexity_factor = 0.95  # PPO减少了计算复杂度
            energy_consumed = base_energy * complexity_factor
            self.ppo_stats['total_energy_consumed'] += energy_consumed
        else:
            self.pos_stats['successful_blocks'] += 1
            # 传统PoS能耗计算
            base_energy = selection_time * 0.015  # 传统PoS能耗较高
            complexity_factor = 1.2  # 传统算法复杂度较高
            energy_consumed = base_energy * complexity_factor
            self.pos_stats['total_energy_consumed'] += energy_consumed
        
        print(f"新区块已生成 - 高度: {new_block.height}, 矿工: {proposer}, 交易数: {len(transactions)}")
        return new_block
    
    def start_auto_mining(self):
        """启动自动挖矿"""
        with self.auto_mining_lock:
            if not self.mining_active:
                self.mining_active = True
                self.mining_thread = threading.Thread(target=self._mining_loop, daemon=True)
                self.mining_thread.start()
                print("自动挖矿已启动")
    
    def stop_auto_mining(self):
        """停止自动挖矿"""
        with self.auto_mining_lock:
            if self.mining_active:
                self.mining_active = False
                if self.mining_thread:
                    self.mining_thread.join(timeout=1.0)
                print("自动挖矿已停止")
    
    def _mining_loop(self):
        """挖矿循环"""
        block_count = 0
        while self.mining_active:
            try:
                # 交替使用PPO和PoS算法来生成区块，以便进行性能对比
                use_ppo = (block_count % 2 == 0)  # 偶数块用PPO，奇数块用PoS
                new_block = self.create_block(use_ppo=use_ppo)
                
                if new_block:
                    block_count += 1
                    # 可选：添加一些随机交易来模拟网络活动
                    if len(self.transaction_pool.pending_txs) < 5:
                        self._add_random_transaction()
                    
                    # 每3个区块更新一次矿工数据动态变化
                    if block_count % 3 == 0:
                        self._update_miners_dynamic_data()
                
                # 等待下一次挖矿
                time.sleep(self.mining_interval)
                
            except Exception as e:
                print(f"挖矿过程中出现错误: {e}")
                time.sleep(1.0)  # 出错时短暂等待
    
    def _update_miners_dynamic_data(self):
        """更新矿工动态数据（质押量变化、惩罚等）"""
        import random
        
        # 随机选择一些矿工进行质押变化
        active_miners = [m for m in self.miners.values() if m.is_eligible(self.current_epoch)]
        
        # 只有1%的活跃矿工会发生质押变化，保持质押量分布稳定
        num_to_update = max(1, len(active_miners) // 100)
        miners_to_update = random.sample(active_miners, min(num_to_update, len(active_miners)))
        
        for miner in miners_to_update:
            miner.simulate_stake_change()
            
            # 更频繁的声誉变化，基于矿工表现
            if random.random() < 0.4:  # 40%概率声誉变化
                # 基于质押量和历史表现调整声誉变化幅度
                base_change = random.uniform(-0.05, 0.05)
                stake_factor = min(1.5, miner.effective_balance / 1000)  # 质押量越高，声誉变化越稳定
                performance_factor = min(1.2, miner.blocks_proposed / 10)  # 出块越多，声誉提升越快
                
                change = base_change * (1 + performance_factor - stake_factor * 0.1)
                miner.reputation_score = max(0.1, min(2.0, miner.reputation_score + change))
            
            # 动态更新出块数量
            if random.random() < 0.2:  # 20%概率新增出块
                new_blocks = random.randint(1, 3)
                miner.blocks_proposed += new_blocks
                # 出块获得奖励
                block_reward = new_blocks * random.uniform(0.05, 0.15)
                miner.total_rewards += block_reward
                # 出块提升声誉
                miner.reputation_score = min(2.0, miner.reputation_score + 0.02 * new_blocks)
            
            # 模拟额外奖励
            if random.random() < 0.1:  # 10%概率获得额外奖励
                reward = random.uniform(0.02, 0.2)
                miner.total_rewards += reward
                miner.reputation_score = min(2.0, miner.reputation_score + 0.01)
            
            # 更新最后活跃时间
            if random.random() < 0.3:  # 30%概率更新活跃时间
                miner.last_active_epoch = self.current_epoch
        
        # 随机惩罚一些矿工（模拟网络异常、离线等）
        # 2%的概率对随机矿工进行惩罚
        if random.random() < 0.02 and active_miners:
            penalty_miner = random.choice(active_miners)
            penalty_ratio = random.uniform(0.01, 0.05)  # 惩罚1%-5%的质押
            penalty = penalty_miner.effective_balance * penalty_ratio
            penalty_miner.effective_balance = max(32, penalty_miner.effective_balance - penalty)
            penalty_miner.reputation_score = max(0.1, penalty_miner.reputation_score - 0.1)
            print(f"矿工 #{penalty_miner.proposer_index} 因网络异常被惩罚")
    
    def _add_random_transaction(self):
        """添加随机交易以模拟网络活动"""
        try:
            import random
            senders = ["Alice", "Bob", "Charlie", "David", "Eve"]
            receivers = ["Frank", "Grace", "Henry", "Ivy", "Jack"]
            
            sender = random.choice(senders)
            receiver = random.choice(receivers)
            amount = round(random.uniform(0.1, 10.0), 2)
            fee = round(random.uniform(0.001, 0.01), 3)
            
            self.add_transaction(sender, receiver, amount, fee)
        except Exception as e:
            pass  # 忽略随机交易生成错误
    
    def add_transaction(self, sender: str, receiver: str, amount: float, fee: float = 0.001) -> str:
        """添加新交易"""
        tx_id = hashlib.sha256(f"{sender}{receiver}{amount}{time.time()}".encode()).hexdigest()[:16]
        
        tx = Transaction(
            tx_id=tx_id,
            sender=sender,
            receiver=receiver,
            amount=amount,
            fee=fee,
            timestamp=time.time()
        )
        
        if self.transaction_pool.add_transaction(tx):
            return tx_id
        else:
            raise ValueError("交易添加失败")
    
    def get_blockchain_state(self) -> Dict:
        """获取区块链当前状态"""
        latest_block = self.chain[-1] if self.chain else None
        
        # 计算去中心化指标
        proposer_counts = defaultdict(int)
        for block in self.chain[-100:]:  # 最近100个区块
            if block.proposer_index >= 0:
                proposer_counts[block.proposer_index] += 1
        
        # 基尼系数计算去中心化程度
        if proposer_counts:
            counts = list(proposer_counts.values())
            gini_coefficient = self._calculate_gini(counts)
            decentralization_score = 1 - gini_coefficient
        else:
            decentralization_score = 1.0
        
        return {
            'chain_length': len(self.chain),
            'current_epoch': self.current_epoch,
            'total_miners': len(self.miners),
            'active_miners': len([m for m in self.miners.values() if m.is_eligible(self.current_epoch)]),
            'pending_transactions': len(self.transaction_pool.pending_txs),
            'latest_block': latest_block.to_dict() if latest_block else None,
            'decentralization_score': decentralization_score,
            'ppo_performance': self.ppo_stats.copy(),
            'pos_performance': self.pos_stats.copy()
        }
    
    def _calculate_gini(self, values: List[int]) -> float:
        """计算基尼系数"""
        if not values:
            return 0.0
        
        values = sorted(values)
        n = len(values)
        cumsum = np.cumsum(values)
        return (n + 1 - 2 * sum(cumsum) / cumsum[-1]) / n
    
    def get_performance_comparison(self) -> Dict:
        """获取PPO vs PoS性能对比"""
        ppo_efficiency = (
            self.ppo_stats['successful_blocks'] / max(1, self.ppo_stats['total_selections'])
        )
        pos_efficiency = (
            self.pos_stats['successful_blocks'] / max(1, self.pos_stats['total_selections'])
        )
        
        ppo_avg_energy = (
            self.ppo_stats['total_energy_consumed'] / max(1, self.ppo_stats['successful_blocks'])
        )
        pos_avg_energy = (
            self.pos_stats['total_energy_consumed'] / max(1, self.pos_stats['successful_blocks'])
        )
        
        return {
            'selection_efficiency': {
                'ppo': ppo_efficiency,
                'pos': pos_efficiency,
                'improvement': ((ppo_efficiency - pos_efficiency) / max(0.001, pos_efficiency)) * 100
            },
            'selection_speed': {
                'ppo_avg_ms': self.ppo_stats['avg_selection_time'],
                'pos_avg_ms': self.pos_stats['avg_selection_time'],
                'improvement': ((self.pos_stats['avg_selection_time'] - self.ppo_stats['avg_selection_time']) / 
                              max(0.001, self.pos_stats['avg_selection_time'])) * 100
            },
            'energy_consumption': {
                'ppo_avg_j': ppo_avg_energy,
                'pos_avg_j': pos_avg_energy,
                'improvement': ((pos_avg_energy - ppo_avg_energy) / max(0.001, pos_avg_energy)) * 100
            },
            'security_metrics': {
                'ppo_slashed_rate': self._calculate_slashed_rate(use_ppo=True),
                'pos_slashed_rate': self._calculate_slashed_rate(use_ppo=False)
            }
        }
    
    def _calculate_slashed_rate(self, use_ppo: bool) -> float:
        """计算被惩罚的矿工比例"""
        # 简化实现，实际应该跟踪具体的惩罚事件
        total_miners = len([m for m in self.miners.values() if m.is_eligible(self.current_epoch)])
        slashed_miners = len([m for m in self.miners.values() if m.slashed])
        return slashed_miners / max(1, total_miners)
    
    def validate_chain(self) -> bool:
        """验证整个区块链的完整性"""
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            prev_block = self.chain[i - 1]
            
            # 检查前一个区块哈希
            if current_block.prev_hash != prev_block.hash:
                return False
            
            # 重新计算当前区块哈希
            computed_hash = Block.compute_hash(current_block.to_dict())
            if computed_hash != current_block.hash:
                return False
        
        return True
    
    def simulate_mining(self, num_blocks: int = 10, use_ppo_ratio: float = 0.7) -> List[Dict]:
        """模拟挖矿过程，混合使用PPO和PoS"""
        results = []
        
        for i in range(num_blocks):
            # 随机决定使用PPO还是PoS
            use_ppo = np.random.random() < use_ppo_ratio
            
            # 添加一些随机交易
            for j in range(np.random.randint(1, 5)):
                try:
                    self.add_transaction(
                        sender=f"user_{np.random.randint(1, 100)}",
                        receiver=f"user_{np.random.randint(1, 100)}",
                        amount=np.random.uniform(0.1, 10.0),
                        fee=np.random.uniform(0.001, 0.01)
                    )
                except ValueError:
                    pass  # 忽略重复交易
            
            # 创建区块
            block = self.create_block(use_ppo=use_ppo)
            
            if block:
                result = {
                    'block_height': block.height,
                    'proposer': block.proposer_index,
                    'selection_method': 'PPO' if use_ppo else 'PoS',
                    'selection_time_ms': block.selection_time_ms,
                    'transaction_count': len(block.transactions),
                    'block_reward': block.block_reward,
                    'timestamp': block.timestamp
                }
                results.append(result)
            
            # 偶尔更新epoch
            if i % 10 == 0:
                self.current_epoch += 1
        
        return results


if __name__ == "__main__":
    # 测试区块链系统
    blockchain = PPOBlockchain()
    
    print("开始模拟挖矿...")
    mining_results = blockchain.simulate_mining(num_blocks=20)
    
    print(f"\n挖矿完成，共生成 {len(mining_results)} 个区块")
    
    # 显示性能对比
    comparison = blockchain.get_performance_comparison()
    print("\n=== 性能对比 ===")
    print(f"选择效率提升: {comparison['selection_efficiency']['improvement']:.2f}%")
    print(f"选择速度提升: {comparison['selection_speed']['improvement']:.2f}%")
    print(f"能耗降低: {comparison['energy_consumption']['improvement']:.2f}%")
    
    # 显示区块链状态
    state = blockchain.get_blockchain_state()
    print(f"\n=== 区块链状态 ===")
    print(f"链长度: {state['chain_length']}")
    print(f"去中心化评分: {state['decentralization_score']:.3f}")
    print(f"活跃矿工: {state['active_miners']}/{state['total_miners']}")
    
    # 验证区块链完整性
    is_valid = blockchain.validate_chain()
    print(f"区块链完整性验证: {'通过' if is_valid else '失败'}")
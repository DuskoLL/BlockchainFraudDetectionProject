#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试模块
用于详细对比PPO模型与传统PoS在各项指标上的性能差异
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from blockchain_engine import PPOBlockchain
from rl_blockchain import RLSelector, PoSSelector, EnergyModel

@dataclass
class BenchmarkResult:
    """基准测试结果"""
    test_name: str
    ppo_metrics: Dict[str, float]
    pos_metrics: Dict[str, float]
    improvement_ratios: Dict[str, float]
    test_duration: float
    timestamp: str
    additional_data: Dict[str, Any] = None

class PerformanceBenchmark:
    """性能基准测试类"""
    
    def __init__(self, blockchain: PPOBlockchain = None):
        self.blockchain = blockchain or PPOBlockchain()
        self.results: List[BenchmarkResult] = []
        self.energy_model = EnergyModel()
        
    def run_selection_efficiency_test(self, num_iterations: int = 1000) -> BenchmarkResult:
        """测试选择效率"""
        print(f"开始选择效率测试 ({num_iterations} 次迭代)...")
        start_time = time.time()
        
        ppo_times = []
        pos_times = []
        ppo_selections = []
        pos_selections = []
        
        # 获取合格的候选者
        from rl_blockchain import filter_eligible
        # 将miners字典转换为DataFrame格式
        miners_data = []
        for proposer_index, miner in self.blockchain.miners.items():
            miners_data.append({
                'Proposer Index': proposer_index,
                'effective_balance': miner.effective_balance,
                'slashed': miner.slashed,
                'activation_epoch': miner.activation_epoch,
                'exit_epoch': miner.exit_epoch
            })
        miners_df = pd.DataFrame(miners_data)
        eligible_candidates = filter_eligible(miners_df, self.blockchain.current_epoch)
        
        if len(eligible_candidates) < 10:
            print(f"警告: 只有 {len(eligible_candidates)} 个合格候选者")
        
        for i in range(num_iterations):
            # PPO选择测试
            ppo_start = time.perf_counter()
            try:
                # 获取当前观察状态
                obs_row = self.blockchain.processed_data.iloc[i % len(self.blockchain.processed_data)]
                ppo_selected, ppo_time, _ = self.blockchain.ppo_selector.select(
                    obs_row, eligible_candidates, self.blockchain.current_epoch
                )
                ppo_end = time.perf_counter()
                ppo_times.append(ppo_time)  # 已经是毫秒
                if ppo_selected is not None:
                    ppo_selections.append(ppo_selected)
            except Exception as e:
                print(f"PPO选择失败 (迭代 {i}): {e}")
                continue

            # PoS选择测试
            pos_start = time.perf_counter()
            try:
                pos_selected, pos_time = self.blockchain.pos_selector.select(
                    eligible_candidates, self.blockchain.current_epoch
                )
                pos_end = time.perf_counter()
                pos_times.append(pos_time)  # 已经是毫秒
                if pos_selected is not None:
                    pos_selections.append(pos_selected)
            except Exception as e:
                print(f"PoS选择失败 (迭代 {i}): {e}")
                continue
        
        # 计算指标
        ppo_avg_time = np.mean(ppo_times) if ppo_times else 0
        pos_avg_time = np.mean(pos_times) if pos_times else 0
        
        # 计算选择多样性 (Gini系数)
        ppo_diversity = self._calculate_selection_diversity(ppo_selections)
        pos_diversity = self._calculate_selection_diversity(pos_selections)
        
        # 计算成功率
        ppo_success_rate = len(ppo_times) / num_iterations
        pos_success_rate = len(pos_times) / num_iterations
        
        ppo_metrics = {
            'avg_selection_time_ms': ppo_avg_time,
            'selection_diversity': ppo_diversity,
            'success_rate': ppo_success_rate,
            'std_selection_time': np.std(ppo_times) if ppo_times else 0
        }
        
        pos_metrics = {
            'avg_selection_time_ms': pos_avg_time,
            'selection_diversity': pos_diversity,
            'success_rate': pos_success_rate,
            'std_selection_time': np.std(pos_times) if pos_times else 0
        }
        
        # 计算改进比率
        improvement_ratios = {
            'speed_improvement': (pos_avg_time - ppo_avg_time) / pos_avg_time if pos_avg_time > 0 else 0,
            'diversity_improvement': (ppo_diversity - pos_diversity) / pos_diversity if pos_diversity > 0 else 0,
            'reliability_improvement': (ppo_success_rate - pos_success_rate) / pos_success_rate if pos_success_rate > 0 else 0
        }
        
        test_duration = time.time() - start_time
        
        result = BenchmarkResult(
            test_name="selection_efficiency",
            ppo_metrics=ppo_metrics,
            pos_metrics=pos_metrics,
            improvement_ratios=improvement_ratios,
            test_duration=test_duration,
            timestamp=datetime.now().isoformat(),
            additional_data={
                'num_iterations': num_iterations,
                'eligible_candidates': len(eligible_candidates),
                'ppo_selections_sample': ppo_selections[:10],
                'pos_selections_sample': pos_selections[:10]
            }
        )
        
        self.results.append(result)
        print(f"选择效率测试完成，耗时 {test_duration:.2f} 秒")
        return result
    
    def run_security_analysis(self, num_blocks: int = 100) -> BenchmarkResult:
        """安全性分析测试"""
        print(f"开始安全性分析测试 ({num_blocks} 个区块)...")
        start_time = time.time()
        
        # 模拟区块生成
        ppo_blocks = []
        pos_blocks = []
        
        # 重置区块链状态
        initial_chain_length = len(self.blockchain.chain)
        
        for i in range(num_blocks):
            # 添加测试交易
            self.blockchain.add_transaction(f"user_{i}", f"user_{i+1}", 1.0)
            
            # PPO区块
            ppo_block = self.blockchain.create_block(use_ppo=True)
            if ppo_block:
                ppo_blocks.append(ppo_block)
            
            # PoS区块 (模拟)
            pos_block = self.blockchain.create_block(use_ppo=False)
            if pos_block:
                pos_blocks.append(pos_block)
        
        # 计算安全性指标
        ppo_security = self._calculate_security_metrics(ppo_blocks)
        pos_security = self._calculate_security_metrics(pos_blocks)
        
        # 计算改进比率
        improvement_ratios = {
            'decentralization_improvement': (ppo_security['decentralization_score'] - pos_security['decentralization_score']) / pos_security['decentralization_score'] if pos_security['decentralization_score'] > 0 else 0,
            'attack_resistance_improvement': (ppo_security['attack_resistance'] - pos_security['attack_resistance']) / pos_security['attack_resistance'] if pos_security['attack_resistance'] > 0 else 0,
            'validator_distribution_improvement': (ppo_security['validator_distribution'] - pos_security['validator_distribution']) / pos_security['validator_distribution'] if pos_security['validator_distribution'] > 0 else 0
        }
        
        test_duration = time.time() - start_time
        
        result = BenchmarkResult(
            test_name="security_analysis",
            ppo_metrics=ppo_security,
            pos_metrics=pos_security,
            improvement_ratios=improvement_ratios,
            test_duration=test_duration,
            timestamp=datetime.now().isoformat(),
            additional_data={
                'num_blocks': num_blocks,
                'ppo_blocks_generated': len(ppo_blocks),
                'pos_blocks_generated': len(pos_blocks)
            }
        )
        
        self.results.append(result)
        print(f"安全性分析测试完成，耗时 {test_duration:.2f} 秒")
        return result
    
    def run_energy_consumption_test(self, num_operations: int = 500) -> BenchmarkResult:
        """能耗测试"""
        print(f"开始能耗测试 ({num_operations} 次操作)...")
        start_time = time.time()
        
        ppo_energy_total = {'total_j': 0, 'compute_j': 0, 'memory_j': 0, 'network_j': 0, 'storage_j': 0}
        pos_energy_total = {'total_j': 0, 'compute_j': 0, 'memory_j': 0, 'network_j': 0, 'storage_j': 0}
        
        # 获取合格的候选者
        from rl_blockchain import filter_eligible
        # 将miners字典转换为DataFrame格式
        miners_data = []
        for proposer_index, miner in self.blockchain.miners.items():
            miners_data.append({
                'Proposer Index': proposer_index,
                'effective_balance': miner.effective_balance,
                'slashed': miner.slashed,
                'activation_epoch': miner.activation_epoch,
                'exit_epoch': miner.exit_epoch
            })
        miners_df = pd.DataFrame(miners_data)
        eligible_candidates = filter_eligible(miners_df, self.blockchain.current_epoch)
        
        for i in range(num_operations):
            # PPO能耗
            block_payload = {'Size': 1024, 'Gas Used': 21000, 'Gas Limit': 30000}
            ppo_energy = self.energy_model.compute_energy_j(
                50.0,  # 假设平均选择时间(ms)
                len(eligible_candidates),
                block_payload
            )
            for key in ppo_energy_total:
                ppo_energy_total[key] += ppo_energy.get(key, 0)
            
            # PoS能耗
            pos_energy = self.energy_model.compute_energy_j(
                20.0,  # 假设平均选择时间(ms)
                len(eligible_candidates),
                block_payload
            )
            for key in pos_energy_total:
                pos_energy_total[key] += pos_energy.get(key, 0)
        
        # 计算平均能耗
        ppo_avg_energy = ppo_energy_total['total_j'] / num_operations
        pos_avg_energy = pos_energy_total['total_j'] / num_operations
        
        ppo_metrics = {
            'avg_energy_per_selection': ppo_avg_energy,
            'total_energy_consumption': ppo_energy_total['total_j'],
            'energy_efficiency_score': 1.0 / ppo_avg_energy if ppo_avg_energy > 0 else 0,
            'compute_energy': ppo_energy_total['compute_j'],
            'memory_energy': ppo_energy_total['memory_j'],
            'network_energy': ppo_energy_total['network_j'],
            'storage_energy': ppo_energy_total['storage_j']
        }
        
        pos_metrics = {
            'avg_energy_per_selection': pos_avg_energy,
            'total_energy_consumption': pos_energy_total['total_j'],
            'energy_efficiency_score': 1.0 / pos_avg_energy if pos_avg_energy > 0 else 0,
            'compute_energy': pos_energy_total['compute_j'],
            'memory_energy': pos_energy_total['memory_j'],
            'network_energy': pos_energy_total['network_j'],
            'storage_energy': pos_energy_total['storage_j']
        }
        
        # 计算改进比率
        improvement_ratios = {
            'energy_reduction': (pos_avg_energy - ppo_avg_energy) / pos_avg_energy if pos_avg_energy > 0 else 0,
            'efficiency_improvement': (ppo_metrics['energy_efficiency_score'] - pos_metrics['energy_efficiency_score']) / pos_metrics['energy_efficiency_score'] if pos_metrics['energy_efficiency_score'] > 0 else 0
        }
        
        test_duration = time.time() - start_time
        
        result = BenchmarkResult(
            test_name="energy_consumption",
            ppo_metrics=ppo_metrics,
            pos_metrics=pos_metrics,
            improvement_ratios=improvement_ratios,
            test_duration=test_duration,
            timestamp=datetime.now().isoformat(),
            additional_data={
                'num_operations': num_operations,
                'eligible_candidates': len(eligible_candidates)
            }
        )
        
        self.results.append(result)
        print(f"能耗测试完成，耗时 {test_duration:.2f} 秒")
        return result
    
    def run_scalability_test(self, candidate_sizes: List[int] = None) -> BenchmarkResult:
        """可扩展性测试"""
        if candidate_sizes is None:
            candidate_sizes = [10, 50, 100, 500, 1000]
        
        print(f"开始可扩展性测试 (候选者数量: {candidate_sizes})...")
        start_time = time.time()
        
        ppo_scalability = []
        pos_scalability = []
        
        for size in candidate_sizes:
            # 创建指定数量的候选者
            test_candidates = dict(list(self.blockchain.miners.items())[:min(size, len(self.blockchain.miners))])
            
            if len(test_candidates) < size:
                print(f"警告: 只有 {len(test_candidates)} 个候选者，少于请求的 {size} 个")
            
            # 测试PPO性能
            ppo_times = []
            for _ in range(10):  # 每个规模测试10次
                start_t = time.perf_counter()
                try:
                    # Convert test_candidates dict to DataFrame for PPO selector
                    test_df = pd.DataFrame([
                        {
                            'Proposer Index': idx,
                            'stake': miner.effective_balance,
                            'reputation': miner.reputation_score,
                            'energy_efficiency': 0.8,  # Default value
                            'uptime': 0.95  # Default value
                        }
                        for idx, miner in test_candidates.items()
                    ])
                    obs_row = test_df.iloc[0] if len(test_df) > 0 else None
                    self.blockchain.ppo_selector.select(test_df, obs_row, self.blockchain.current_epoch)
                    end_t = time.perf_counter()
                    ppo_times.append((end_t - start_t) * 1000)
                except Exception:
                    continue
            
            # 测试PoS性能
            pos_times = []
            for _ in range(10):
                start_t = time.perf_counter()
                try:
                    # Convert test_candidates dict to DataFrame for PoS selector
                    test_df = pd.DataFrame([
                        {
                            'Proposer Index': idx,
                            'stake': miner.effective_balance,
                            'reputation': miner.reputation_score,
                            'energy_efficiency': 0.8,  # Default value
                            'uptime': 0.95  # Default value
                        }
                        for idx, miner in test_candidates.items()
                    ])
                    self.blockchain.pos_selector.select(test_df, self.blockchain.current_epoch)
                    end_t = time.perf_counter()
                    pos_times.append((end_t - start_t) * 1000)
                except Exception:
                    continue
            
            ppo_avg = np.mean(ppo_times) if ppo_times else float('inf')
            pos_avg = np.mean(pos_times) if pos_times else float('inf')
            
            ppo_scalability.append({
                'candidate_size': len(test_candidates),
                'avg_time_ms': ppo_avg,
                'throughput': 1000 / ppo_avg if ppo_avg > 0 else 0
            })
            
            pos_scalability.append({
                'candidate_size': len(test_candidates),
                'avg_time_ms': pos_avg,
                'throughput': 1000 / pos_avg if pos_avg > 0 else 0
            })
        
        # 计算整体性能指标
        ppo_metrics = {
            'avg_throughput': np.mean([s['throughput'] for s in ppo_scalability]),
            'scalability_factor': self._calculate_scalability_factor(ppo_scalability),
            'performance_degradation': self._calculate_performance_degradation(ppo_scalability)
        }
        
        pos_metrics = {
            'avg_throughput': np.mean([s['throughput'] for s in pos_scalability]),
            'scalability_factor': self._calculate_scalability_factor(pos_scalability),
            'performance_degradation': self._calculate_performance_degradation(pos_scalability)
        }
        
        # 计算改进比率
        improvement_ratios = {
            'throughput_improvement': (ppo_metrics['avg_throughput'] - pos_metrics['avg_throughput']) / pos_metrics['avg_throughput'] if pos_metrics['avg_throughput'] > 0 else 0,
            'scalability_improvement': (ppo_metrics['scalability_factor'] - pos_metrics['scalability_factor']) / pos_metrics['scalability_factor'] if pos_metrics['scalability_factor'] > 0 else 0
        }
        
        test_duration = time.time() - start_time
        
        result = BenchmarkResult(
            test_name="scalability",
            ppo_metrics=ppo_metrics,
            pos_metrics=pos_metrics,
            improvement_ratios=improvement_ratios,
            test_duration=test_duration,
            timestamp=datetime.now().isoformat(),
            additional_data={
                'candidate_sizes': candidate_sizes,
                'ppo_scalability_data': ppo_scalability,
                'pos_scalability_data': pos_scalability
            }
        )
        
        self.results.append(result)
        print(f"可扩展性测试完成，耗时 {test_duration:.2f} 秒")
        return result
    
    def run_comprehensive_benchmark(self) -> Dict[str, BenchmarkResult]:
        """运行综合基准测试"""
        print("开始综合基准测试...")
        start_time = time.time()
        
        results = {}
        
        # 运行所有测试
        try:
            results['selection_efficiency'] = self.run_selection_efficiency_test(500)
        except Exception as e:
            print(f"选择效率测试失败: {e}")
        
        try:
            results['security_analysis'] = self.run_security_analysis(50)
        except Exception as e:
            print(f"安全性分析测试失败: {e}")
        
        try:
            results['energy_consumption'] = self.run_energy_consumption_test(200)
        except Exception as e:
            print(f"能耗测试失败: {e}")
        
        try:
            results['scalability'] = self.run_scalability_test([10, 50, 100, 200])
        except Exception as e:
            print(f"可扩展性测试失败: {e}")
        
        total_duration = time.time() - start_time
        print(f"综合基准测试完成，总耗时 {total_duration:.2f} 秒")
        
        return results
    
    def _calculate_selection_diversity(self, selections: List[int]) -> float:
        """计算选择多样性 (基于Gini系数)"""
        if not selections:
            return 0.0
        
        # 统计每个候选者被选中的次数
        selection_counts = {}
        for selection in selections:
            selection_counts[selection] = selection_counts.get(selection, 0) + 1
        
        # 计算Gini系数
        counts = list(selection_counts.values())
        if len(counts) <= 1:
            return 1.0
        
        counts.sort()
        n = len(counts)
        cumsum = np.cumsum(counts)
        gini = (n + 1 - 2 * sum((n + 1 - i) * y for i, y in enumerate(cumsum))) / (n * sum(counts))
        
        return 1 - gini  # 转换为多样性分数 (越高越好)
    
    def _calculate_security_metrics(self, blocks: List) -> Dict[str, float]:
        """计算安全性指标"""
        if not blocks:
            return {
                'decentralization_score': 0.0,
                'attack_resistance': 0.0,
                'validator_distribution': 0.0
            }
        
        # 统计提议者分布
        proposer_counts = {}
        for block in blocks:
            proposer = block.proposer_index
            proposer_counts[proposer] = proposer_counts.get(proposer, 0) + 1
        
        # 计算去中心化分数 (基于提议者分布的均匀性)
        total_blocks = len(blocks)
        unique_proposers = len(proposer_counts)
        
        if unique_proposers == 0:
            return {
                'decentralization_score': 0.0,
                'attack_resistance': 0.0,
                'validator_distribution': 0.0
            }
        
        # 理想情况下每个提议者的区块数
        ideal_blocks_per_proposer = total_blocks / unique_proposers
        
        # 计算分布的标准差
        variance = sum((count - ideal_blocks_per_proposer) ** 2 for count in proposer_counts.values()) / unique_proposers
        std_dev = np.sqrt(variance)
        
        # 去中心化分数 (标准差越小，去中心化程度越高)
        decentralization_score = max(0, 1 - (std_dev / ideal_blocks_per_proposer)) if ideal_blocks_per_proposer > 0 else 0
        
        # 攻击抵抗力 (最大提议者占比的倒数)
        max_proposer_ratio = max(proposer_counts.values()) / total_blocks
        attack_resistance = 1 - max_proposer_ratio
        
        # 验证者分布均匀性
        validator_distribution = unique_proposers / len(self.blockchain.miners) if len(self.blockchain.miners) > 0 else 0
        
        return {
            'decentralization_score': decentralization_score,
            'attack_resistance': attack_resistance,
            'validator_distribution': validator_distribution
        }
    
    def _calculate_scalability_factor(self, scalability_data: List[Dict]) -> float:
        """计算可扩展性因子"""
        if len(scalability_data) < 2:
            return 1.0
        
        # 计算吞吐量随候选者数量的变化率
        throughputs = [d['throughput'] for d in scalability_data]
        sizes = [d['candidate_size'] for d in scalability_data]
        
        # 线性回归计算斜率
        if len(throughputs) > 1:
            slope = np.polyfit(sizes, throughputs, 1)[0]
            return max(0, 1 + slope)  # 正斜率表示良好的可扩展性
        
        return 1.0
    
    def _calculate_performance_degradation(self, scalability_data: List[Dict]) -> float:
        """计算性能退化程度"""
        if len(scalability_data) < 2:
            return 0.0
        
        first_throughput = scalability_data[0]['throughput']
        last_throughput = scalability_data[-1]['throughput']
        
        if first_throughput == 0:
            return 1.0
        
        degradation = (first_throughput - last_throughput) / first_throughput
        return max(0, degradation)
    
    def generate_report(self, save_path: str = None) -> Dict[str, Any]:
        """生成基准测试报告"""
        if not self.results:
            print("没有可用的测试结果")
            return {}
        
        report = {
            'summary': {
                'total_tests': len(self.results),
                'test_timestamp': datetime.now().isoformat(),
                'blockchain_state': {
                    'chain_length': len(self.blockchain.chain),
                    'total_miners': len(self.blockchain.miners),
                    'active_miners': len(self.blockchain.miners)
                 }
             },
            'results': {},
            'overall_improvements': {}
        }
        
        # 整理测试结果
        for result in self.results:
            report['results'][result.test_name] = {
                'ppo_metrics': result.ppo_metrics,
                'pos_metrics': result.pos_metrics,
                'improvement_ratios': result.improvement_ratios,
                'test_duration': result.test_duration,
                'timestamp': result.timestamp
            }
        
        # 计算总体改进
        all_improvements = []
        for result in self.results:
            for key, value in result.improvement_ratios.items():
                if isinstance(value, (int, float)) and not np.isnan(value) and not np.isinf(value):
                    all_improvements.append(value)
        
        if all_improvements:
            report['overall_improvements'] = {
                'average_improvement': np.mean(all_improvements),
                'median_improvement': np.median(all_improvements),
                'max_improvement': np.max(all_improvements),
                'min_improvement': np.min(all_improvements)
            }
        
        # 保存报告
        if save_path:
            try:
                with open(save_path, 'w', encoding='utf-8') as f:
                    json.dump(report, f, indent=2, ensure_ascii=False)
                print(f"基准测试报告已保存到: {save_path}")
            except Exception as e:
                print(f"保存报告失败: {e}")
        
        return report
    
    def export_results_to_csv(self, save_path: str = "benchmark_results.csv"):
        """导出结果到CSV文件"""
        if not self.results:
            print("没有可用的测试结果")
            return
        
        data = []
        for result in self.results:
            row = {
                'test_name': result.test_name,
                'timestamp': result.timestamp,
                'test_duration': result.test_duration
            }
            
            # 添加PPO指标
            for key, value in result.ppo_metrics.items():
                row[f'ppo_{key}'] = value
            
            # 添加PoS指标
            for key, value in result.pos_metrics.items():
                row[f'pos_{key}'] = value
            
            # 添加改进比率
            for key, value in result.improvement_ratios.items():
                row[f'improvement_{key}'] = value
            
            data.append(row)
        
        try:
            df = pd.DataFrame(data)
            df.to_csv(save_path, index=False, encoding='utf-8')
            print(f"基准测试结果已导出到: {save_path}")
        except Exception as e:
            print(f"导出CSV失败: {e}")

def main():
    """主函数 - 运行基准测试"""
    print("PPO区块链性能基准测试")
    print("=" * 50)
    
    # 创建基准测试实例
    benchmark = PerformanceBenchmark()
    
    # 运行综合测试
    results = benchmark.run_comprehensive_benchmark()
    
    # 生成报告
    report = benchmark.generate_report("benchmark_report.json")
    
    # 导出CSV
    benchmark.export_results_to_csv("benchmark_results.csv")
    
    # 打印摘要
    print("\n基准测试摘要:")
    print(f"总测试数: {len(results)}")
    
    if 'overall_improvements' in report:
        improvements = report['overall_improvements']
        print(f"平均改进: {improvements.get('average_improvement', 0):.2%}")
        print(f"最大改进: {improvements.get('max_improvement', 0):.2%}")
    
    for test_name, result in results.items():
        print(f"\n{test_name}:")
        for metric, improvement in result.improvement_ratios.items():
            print(f"  {metric}: {improvement:.2%}")

if __name__ == "__main__":
    main()
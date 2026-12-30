<script setup>
import { computed, ref } from 'vue'
import Diagram from '../planning/Diagram.vue'

const labels = ['源程序与状态', '捕获与导入', '公共图与分析', '优化与目标选择', '部署制品', '装载与分派', '执行与回收']
const phases = [
  { name: '最初的服务', rows: [
      '两行特征，固定参数，返回评分 Y',
      'Python 取出权重和偏置，调用三个函数',
      '乘积 C → 加偏置 Z → 激活 Y',
      '分别调用三个 CPU 函数',
      'Python 程序、模型和计算库',
      '宿主在启动时加载这一份模型',
      '同步返回 Y，释放本次调用的 C 和 Z'
    ], reason: '宿主还在场，它知道参数在哪里，也知道怎样把三个函数接起来。' },
  { name: '禁用 Python', rows: {
      1: '在构建机导入 A，记录 W 的下标对应',
      2: 'X、W、b 显式传入，C 和 Z 都只读一次',
      3: '点积结束再加偏置、激活，消去中间数组',
      4: '原生宿主、两行 CPU 入口和接口清单',
      5: '核对清单与参数布局，绑定原生函数',
      6: '一次同步调用，直接写入私有结果区'
    }, reason: '数学定义没变。取参数、分配与调用的责任要随程序一起交给部署机。' },
  { name: '批量可变', rows: {
      0: '接受 2 到 8 行，仍然每行返回两列',
      1: '保留行数 M 和权重方向，输出为 M × 2',
      2: '各行独立，允许分块后按序拼接',
      3: '增加单行版本，原两行版本继续使用',
      4: '必备单行入口、可选双行入口、分块规则',
      5: '装载时查覆盖，接单时按实际 M 分块',
      6: '每行读三项、写两项，整批成功后交付'
    }, reason: '拿掉两行入口，所有批量仍能运行。只保留两行入口，三行请求就会缺一行。' },
  { name: '在线更新', rows: {
      0: '一批样本只使用一个参数快照',
      4: '原代码加上获取与释放整代参数的接口',
      5: '接单时绑定一代 W 和 b，传给所有行块',
      6: '发布新版后，旧请求仍持有旧快照'
    }, reason: '计算库通过参数读权重，未把它们编进代码。要改变的是跨越多次调用的参数寿命。' },
  { name: '增加设备', rows: {
      2: 'C → Z → Y 仍逐行独立，设备可读原权重布局',
      3: '四行可另选设备乘法和后处理，保留 CPU',
      4: '增加设备代码、布局说明与传输计划',
      5: '核对能力、形状和参数副本后再选路径',
      6: '上传 → 乘法 → 后处理 → 下载，等完成通知'
    }, reason: '设备路径重新分开了两个内核，乘积区要保留到后处理读完。' },
  { name: '中途失败', rows: {
      0: '2 至 8 行，重试仍用接单时的参数',
      3: '四行可用设备，保留 CPU 分块重算路径',
      4: '原生宿主、两套代码和失败恢复规则',
      5: '保留原始 X 和同代主机参数，每次另取结果区',
      6: '只交付一次，确认最后一次读完才归还输入'
    }, reason: '即使 CPU 代码始终可用，恢复还要用到接单时的那一份参数。' }
]
const stage = ref(0)
const rows = computed(() => phases.slice(1, stage.value+1).reduce(
  (state, step) => Object.assign(state, step.rows), [...phases[0].rows]))
const changed = i => stage.value > 0 && i in phases[stage.value].rows
</script>
<template>
  <Diagram title="评分服务的演进　从程序到一次交付">
    <div class="switches">
      <button v-for="(p,i) in phases" :key="p.name" :aria-pressed="stage===i" @click="stage=i">{{p.name}}</button>
    </div>
    <p class="sub">条件逐项累加。◆ 标出相对上一步发生变化的部分。</p>
    <div class="service-flow">
      <template v-for="(title,i) in labels" :key="title">
        <div v-if="i===4 || i===5" class="crossing">{{ i===4 ? '↓　构建结束，交出制品' : '↓　部署机接手' }}</div>
        <div class="step" :class="{now:changed(i)}">
          <strong>{{ changed(i)?'◆ ':'' }}{{title}}</strong>
          <span>{{rows[i]}}</span>
        </div>
      </template>
    </div>
    <div class="note" aria-live="polite">{{ phases[stage].reason }}</div>
  </Diagram>
</template>
<style scoped>
.service-flow { margin: .6rem 0 .85rem; display:grid; gap:5px; }
.step { padding:8px 10px; border:1px solid var(--art-line); border-radius:7px;
  display:grid; grid-template-columns:9em minmax(0,1fr); gap:5px; background:var(--vp-c-bg); }
.step strong { font-weight:600; }
.step span { color:var(--vp-c-text-1); }
.crossing { text-align:center; color:var(--vp-c-text-2); font-size:.85rem; }
@media (max-width: 650px) { .step { grid-template-columns:1fr; gap:1px; } }
</style>

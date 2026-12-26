<script setup>
import { computed, ref } from 'vue'
import '../gpu/panels.css'

// Snapshots in dependency order. No event duration is implied.
const steps = [
  [0, '启动', '第一份分数写完', 'S₀', '空', '空', '空',
    'K₀ 已到。A 的分数占用左边 128 列。比较下方两种布局，判断此时能否写入 B 的分数。'],
  [1, '启动', '第二份分数有独立地址', 'S₀', 'S₀', '空', '空',
    '两块查询共用 K₀。写 B 不用等 A 的 Softmax 组读完。现在 K₀ 的两次读取都已完成。'],
  [1, '启动', 'A 的分数进入寄存器', '已读', 'S₀', '空', '空',
    'A 组的每个线程读出一行 128 个分数。旧的 S₀ 用完了，腾出的后半区将用来存放权重。'],
  [2, '启动', 'A 先交出 96 列权重', '前段', 'S₀', '初始', '空',
    '第一块没有旧输出要校正。V₀ 就绪后，值乘法可以先沿 96 个键累加。剩下 32 个键仍不能读。'],
  [2, '启动', 'A 的尾段也已交付', 'P₀', '已读', '累加中', '空',
    '尾段已写入并发出通知。值乘法仍在读 P₀，不能提前把下一块分数写到相同地址。'],
  [3, '稳态', 'A 的存储第一次复用', 'S₁', 'P₀', 'U₀', '空',
    'A 已用完 P₀。矩阵单元写入 A 的 S₁。B 还需要它自己的 P₀ 和两块查询共用的 V₀。'],
  [4, '稳态', 'B 完成第一次值乘法', '已读', '空', 'U₀', 'U₀',
    'B 用完 V₀，搬运组可以回收这份 V 的缓冲。A 组已根据 S₁ 算出尺度变换，交给校正组。'],
  [5, '稳态', 'A 的前 96 列已到，旧分子仍待校正', '前段', 'S₁', '待校正', 'U₀',
    '即便 A 的前 96 列已经写好，若旧输出还在原尺度，值乘法仍须等待。这是一种可能的到达顺序。'],
  [6, '稳态', 'A 的旧输出换到新尺度', 'P₁', '已读', 'α₁U₀', 'U₀',
    '两项条件都满足，A 才能把新的贡献加到原处。这里连尾段也已到达。'],
  [7, '稳态', 'A 前进到第三个键块', 'S₂', 'P₁', 'U₁', 'α₁U₀',
    '注意同一列里的下标差。A 有了第 2 块的分数，分子只加到了第 1 块。B 还要做第 1 块的值乘法。'],
  [8, '稳态', 'B 追上 A 的分子进度', '已读', '空', 'U₁', 'U₁',
    '第 1 块的两次值乘法都结束。B 也能复用自己的分数区。两份分子的行尺度分别计算。'],
  [9, '排空', '最后一份分数已就绪', 'P₂', 'S₂', 'α₂U₁', 'U₁',
    '两个查询块都已读取 K₂。没有下一块 K，仍有两次值乘法要做。'],
  [10, '排空', '最后一次更新 A', '空', 'P₂', 'U₂', 'α₂U₁',
    'A 的最终分子已就绪。这次没有后继分数可以间接证明完成，要把完成通知交给校正组。'],
  [11, '排空', '最后一次更新 B', '空', '空', 'U₂', 'U₂',
    '矩阵 warp 已为 A、B 分别发出完成通知。校正组对每块先取最终行和，再确认相应分子完成，即可归一化。两块不必等齐。'],
  [11, '排空', '归一化并写回', '空', '空', '已读', '已读',
    '校正组读完分子并用各行的最终行和归一化，结果交给写回路径。两块 TMEM 输出区不再被读取。'],
]
const ops = ['A·QK₀','B·QK₀','A·PV₀','A·QK₁','B·PV₀','B·QK₁','A·PV₁','A·QK₂','B·PV₁','B·QK₂','A·PV₂','B·PV₂']
const go = [0,1,3,5,6,7,8,9,10,11,12,13]
const i = ref(0)
const s = computed(() => steps[i.value])
const single = ref(false)
const slots = computed(() => [s.value[3], s.value[4]])
const score = v => v.startsWith('S')
const prob = v => v.startsWith('P') || v === '前段'
</script>

<template>
<figure class="ker life">
<div class="panel">
  <div class="top">两块查询，共用三块键值<span class="label">矩阵操作的先后次序</span></div>
  <div class="path">
    <button v-for="(op,j) of ops" :key="op" :class="{past:j<s[0]}" :aria-pressed="j===s[0]"
            @click="i=go[j]">{{op}}</button>
  </div>
  <div class="options nav">
    <button :disabled="i===0" @click="i--">上一步</button>
    <span>{{s[1]}}　{{i+1}} / {{steps.length}}</span>
    <button :disabled="i===steps.length-1" @click="i++">下一步</button>
  </div>
  <label class="line"><span class="label">依赖快照</span>
    <input v-model.number="i" type="range" min="0" :max="steps.length-1" :aria-valuetext="s[2]">
  </label>
  <div class="map">
    <div v-for="(v,j) of slots" :key="j" class="lane">
      <div>{{j?'B':'A'}} · {{j? '128–255':'0–127'}} 列</div>
      <div class="bank">
        <div v-if="score(v)" class="score">{{v}} · FP32</div>
        <template v-else-if="prob(v)">
          <div class="idle" :class="{half:v==='前段'}">空</div>
          <div v-if="v==='前段'" class="part">96</div>
          <div v-else class="prob">{{v}}</div>
          <div v-if="v==='前段'" class="tail" title="后 32 列未交付"></div>
        </template>
        <div v-else class="idle">{{v}}</div>
      </div>
      <div>分子 · {{j? '384–511':'256–383'}} 列</div>
      <div class="sum" :class="{held:s[j+5]==='待校正',idle:['空','已读'].includes(s[j+5])}">{{s[j+5]}}</div>
    </div>
  </div>
  <div class="answer" aria-live="polite"><b>{{s[2]}}</b><br>{{s[7]}}</div>
  <details>
    <summary>启动时，若只有一份分数空间</summary>
    <div class="label">单独回到 A 刚写完 S₀ 的时刻。剩余 128 KiB 的两种分配</div>
    <div class="options">
      <button :aria-pressed="!single" @click="single=false">两份 S，各自覆盖</button>
      <button :aria-pressed="single" @click="single=true">一份 S，另存两份 P</button>
    </div>
    <div class="bank">
      <div class="score">A · S₀</div>
      <template v-if="single"><div class="reserve">P ᴬ</div><div class="reserve">P ᴮ</div></template>
      <div v-else class="ready">可写 B · S₀</div>
    </div>
    <p aria-live="polite">{{single?'两份 P 各有专用位置。但 B 也要用左侧 S，须等 A 读完。':'右侧可立即写 B。代价是下一轮 A 的 S 必须等同一块里的 P 消费完。'}}</p>
  </details>
</div>
<figcaption>可以点击矩阵操作跳转，或逐步看同一操作的交接。每条横条按 32 位物理列分配。橙色的 96 个 BF16 权重占 48 列，斜纹是尚未交付的 16 列。这里画出一种满足依赖的顺序，格宽和步数不表示耗时。</figcaption>
</figure>
</template>

<style scoped>
.path{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:5px}
.path button{font-size:13px;font-variant-numeric:tabular-nums;min-height:34px;border-radius:5px;background:var(--vp-c-bg-soft);border:1px solid var(--edge)}
.path .past{color:var(--hint);background:var(--tile)}
.path button[aria-pressed=true]{color:var(--vp-button-brand-text);background:var(--vp-button-brand-bg);font-weight:650}
.nav{justify-content:space-between;margin:14px 0 5px}
.ker button:disabled{opacity:.5;cursor:default}
.map{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.lane{text-align:center;font-size:13px;color:var(--hint)}
.bank,.sum{display:flex;height:36px;align-items:stretch;gap:1px;border-radius:5px;overflow:hidden;margin:4px 0 10px;border:1px solid var(--edge)}
.bank>div,.sum{display:grid;place-items:center;font-weight:600;font-size:14px}
.bank>div{flex:8 1 0}
.score,.sum{background:var(--tile);color:var(--ac)}
.prob,.part,.held,.ready{background:var(--warm);color:var(--amber)}
.bank .idle,.sum.idle,.bank .reserve{background:var(--vp-c-bg-soft);color:var(--hint);font-weight:400}
.bank .part{flex:3 1 0}
.bank .tail{flex:1 1 0;background:repeating-linear-gradient(120deg,var(--edge) 0px,var(--edge) 2px,transparent 2px,transparent 5px)}
.bank .reserve{flex:4 1 0}
.bank .idle.half{flex:4 1 0}
.life details{margin-top:12px}
.life summary{color:var(--ac);font-size:14px;cursor:pointer}
.life details .label{margin-top:8px}
.life details p{font-size:14px;line-height:1.65;margin:6px 0}
@media(max-width:540px){.path{grid-template-columns:repeat(3,minmax(0,1fr))}.map{gap:7px}.nav span{font-size:13px}}
</style>

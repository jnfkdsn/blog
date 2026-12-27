<script setup>
import {computed, ref} from 'vue'
import '../gpu/panels.css'

// One valid interleaving in a full four-page span. Never infer time from step number.
const frames = [
  ['两页打分', '读页 0 的九片，形成分数。', '读页 1 的九片，形成分数。',
   '两组都已把查询的第 8 片另存为 rQ8。打分以后，键的第 8 片不再参与乘值，但会随右半一起换页。'],
  ['本组乘值', '发布第一个缩放因子，发射 P₀ × 页 0 左半。', '等第一个缩放因子，更新最大值。先通知第二个缩放因子就绪，再存 P₁，发射 P₁ × 页 1 右半。',
   '两次乘法都从寄存器读本组权重。共享区 sP1 借用了原来存放查询第 8 片的 8 KiB。'],
  ['先换左半', '等左半乘完和第二个缩放因子。发起页 2 左半搬运，修正并发布 P₀。', '页 1 右半的乘法可以仍在执行。等 sP0Ready。',
   '只有 sK0 的前四片已交给新页。组 1 还要用页 0 右半，不能一次覆盖整页。'],
  ['交叉乘值', '收到组 1 的发射通知，修正左半累加器，用 sP1 乘页 1 左半。', '先从 sP0 读 P₀，发射页 0 右半的乘法，再通知组 0。',
   '权重跨组，输出不换组。组 1 通知的是已经发射，页 0 右半此时仍须保留。'],
  ['新旧交叠', '页 2 前四片逐片到达，发射四组新点积。页 1 左半仍待确认。', 'wait<1> 后发起页 3 后五片搬运，页 0 右半的旧乘法可以仍在执行。',
   '同一个缓冲里有两代页。选下面任一段，查看它最后一次被谁读，以及何时可以覆盖。'],
  ['补齐搬运', 'wait<4> 放行页 1 左半，发起页 3 前四片搬运。', 'wait<0> 放行页 0 右半，发起页 2 后五片搬运。',
   '旧页已全部让出。新页的搬运一经发起就占用目标区域，使用它还须等对应的 TMA 屏障。'],
  ['下一对页', '用页 2 的 4–8 片续算，九片合成一份分数。', '页 3 先算 4–8，再算 0–3，得到另一份分数。',
   '图示两组都已等到打分完成。新一轮的查询第 8 片仍从 rQ8 取得。']
]
// A range is released only when its last asynchronous reader has completed.
const parts = [
  [0,0,2,'组 0 用 P₀ 读页 0 左半。wait<0> 等这次乘法完成，再等 sScale1Ready。','组 0 每到一片就能开始页 2 点积的相应部分。'],
  [0,1,5,'组 1 用 sP0 读页 0 右半。等到 wait<0> 才能让出这片区域。','组 0 把页 2 的后五片加进已有的部分和。'],
  [1,0,5,'组 0 用 sP1 读页 1 左半。后面已提交四组页 2 点积，wait<4> 保证更早的这次读已经结束。','组 1 计算页 3 时最后才用这四片。'],
  [1,1,4,'组 1 用 P₁ 读页 1 右半。wait<1> 允许更新右半输出的页 0 乘法继续，旧的页 1 读取必须结束。','组 1 从这五片开始计算页 3 的分数。']
]
const step = ref(4)
const chosen = ref(2)
const frame = computed(()=>frames[step.value])
const part = computed(()=>parts[chosen.value])
function state(i) {
  if (step.value < parts[i][2]) return 0
  if (step.value===6 || (i===0 && step.value>=4)) return 2
  return 1
}
const labels=['保留','搬入中','已到达']
// Last-use guarantees, not measured completion times.
function product(group, page) {
  const issued = group===page ? 1 : 3
  const released = parts[2*page+group][2]
  if (step.value<issued) return '待发'
  return step.value<released ? '已发' : '完成'
}
const range=i=>parts[i][1]?'4–8':'0–3'
</script>

<template>
<figure class="ker pageflow">
  <div class="panel">
    <div class="top">一对页如何让位给下一对页<span class="label">{{ step+1 }} / 7</span></div>
    <div class="options" role="group" aria-label="流水位置">
      <button v-for="(s,i) in frames" :key="s[0]" :aria-pressed="step===i" @click="step=i">{{ s[0] }}</button>
    </div>
    <div class="groups">
      <div v-for="i in [0,1]" :key="i">
        <b>组 {{ i }} · {{ i ? '右' : '左' }} 256 列</b>
        <div class="terms">
          <span v-for="page in [0,1]" :key="page" :data-done="product(i,page)==='完成'">
            {{ page ? 'P₁' : 'P₀' }} × {{ page ? 'V₁' : 'V₀' }}{{ i ? '右' : '左' }} · {{ product(i,page) }}
          </span>
        </div>
        <div>{{ frame[1+i] }}</div>
      </div>
    </div>
    <div class="aside">查询第 8 片 → rQ8　<span>{{ step===0?'原空间仍存查询':'原空间 → sP1' }}</span></div>
    <div class="note" aria-live="polite">{{ frame[3] }}</div>
    <div v-for="b in [0,1]" :key="b" class="bank">
      <b>sK{{ b }}</b>
      <button v-for="i in [2*b,2*b+1]" :key="i" :data-state="state(i)" :aria-pressed="i===chosen"
        :aria-label="'sK'+b+' 分片 '+range(i)" @click="chosen=i">
        <span class="tiles"><span v-for="j in (i%2?5:4)" :key="j">{{ j-1+(i%2?4:0) }}</span></span>
        <span>页 {{ b+(state(i)?2:0) }} · {{ labels[state(i)] }}</span>
      </button>
    </div>
    <div class="answer" aria-live="polite">
      <b>sK{{ part[0] }} 的 {{ range(chosen) }} 片</b>
      <div>{{ part[3] }}</div>
      <div v-if="part[1]">其中第 8 片只打分，乘值读的是 4–7。</div>
      <div>{{ part[4] }}</div>
    </div>
  </div>
  <figcaption>选择上方的进度和下方的分片。图中只画一种可能的交叠，不表示实际耗时。乘法标为“完成”表示已等到可以覆盖旧分片。搬入中的分片须等各自的屏障才能用。</figcaption>
</figure>
</template>

<style scoped>
.groups{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.groups>div{padding:8px 10px;background:var(--vp-c-bg-soft);border-radius:6px}
.groups b{display:block;font-size:13px;margin-bottom:4px}
.terms{display:flex;flex-wrap:wrap;gap:2px 12px;font-size:12px;color:var(--hint);margin:3px 0 5px}
.terms span[data-done="true"]{color:var(--ac)}
.aside{color:var(--hint);font-size:13px;margin-top:10px}
.aside span{color:var(--ac)}
.bank{display:grid;grid-template-columns:2.25em minmax(0,4fr) minmax(0,5fr);align-items:center;gap:5px;margin:8px 0;font-size:13px}
.bank button{border:1px solid transparent;border-radius:6px;background:var(--warm);color:var(--amber);padding:4px 2px}
.bank button[data-state="1"]{background:var(--vp-c-bg-soft);color:var(--text)}
.bank button[data-state="2"]{background:var(--tile);color:var(--ac)}
.bank button[aria-pressed="true"]{border-color:var(--text);box-shadow:0 0 0 1px var(--text)}
.tiles{display:flex}
.tiles span{flex:1}
.tiles span+span{border-left:1px solid var(--edge)}
@media(max-width:470px){.groups{grid-template-columns:1fr;gap:5px}.groups b{display:inline;margin-right:8px}.bank{font-size:12px;gap:4px}.note{font-size:13px}}
</style>

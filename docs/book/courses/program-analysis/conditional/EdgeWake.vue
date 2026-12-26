<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const events=[
  ['入口送入 0','0','⊥','⊥','A→H','这次 φ 只读入口。'],
  ['比较和真边','0','真','⊥','A→H　H→B','B 第一次活跃，开始计算加法和复制。'],
  ['回边的值就绪','0','真','1','A→H　H→B','next 已经算出，B→H 还没激活。此时 φ 的答案仍是 0。'],
  ['跳转激活回边','0','真','1','A→H　H→B　B→H','φ 需要重算。这里显示的是它更新前的旧值。'],
  ['φ 吸收第二项','⊤','真','1','A→H　H→B　B→H','0 与 1 相遇，i 退化到顶。比较和加法正在等待更新。'],
  ['重新计算比较和加法','⊤','⊤','1','A→H　H→B　B→H','条件和加法结果都成为顶。分支排在复制之前。'],
  ['假边也开放','⊤','⊤','1','A→H　H→B　B→H　H→R','出口已能到达。最初的真边还保留着。'],
  ['复制与最后一次 φ','⊤','⊤','⊤','A→H　H→B　B→H　H→R','next 也变成顶。φ 再次合流，答案不变。']
]
const k=ref(2)
const row=computed(()=>events[k.value])
</script>
<template>
  <StudyFigure label="later · 先进先出的分析事件">
    <div class="controls">
      <button @click="k=0">入口</button>
      <button @click="k--" :disabled="k===0">上一步</button>
      <button @click="k++" :disabled="k===events.length-1">下一步</button>
      <button @click="k=events.length-1">到稳定</button>
    </div>
    <div class="sheet" aria-live="polite">
      <b>{{ k+1 }} / {{events.length}}　{{row[0]}}</b>
      <div class="cells">
        <div v-for="(name,j) in ['i','条件 c','next']" :key="name" :class="{active:k>0&&events[k-1][j+1]!==row[j+1]}">
          {{name}}<br><b>{{row[j+1]}}</b>
        </div>
      </div>
      <span class="value">{{row[4]}}</span>
      <div>{{row[5]}}</div>
    </div>
    <div class="hint">⊥ 尚无贡献　⊤ 无法限定为一个常量。相邻事件可合在一步，显示的是求解表。</div>
  </StudyFigure>
</template>
<style scoped>.cells{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:12px 0}.cells div{text-align:center;border:1px solid var(--line);border-radius:7px;padding:6px}.cells b{font-size:19px}.value{display:block;margin:8px 0}</style>

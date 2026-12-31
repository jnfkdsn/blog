<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["原序回送","翻转并查表","翻转却按行号加"]
const from=computed(()=>pick.value?['B 的两项','A 的第二项']:['A 的第二项','B 的两项'])
const dest=computed(()=>pick.value===1?['B','A']:['A','B'])
</script>

<template>
  <figure class="di cp ep" data-demo="ReturnTicket">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">秩 0 留有 A 的第一项。下面两份结果来自秩 2。</div>
    <div v-for="(item,i) of from" :key="item" class="state" :class="{mark:dest[i]!==item[0]}">
      <small>返回段第 {{i}} 行 · 原偏移 {{item[0]==='A'?0:1}}</small>
      <div class="tally"><b>{{item}}</b><span>→ 加到 {{dest[i]}}</span></div>
    </div>
    <div class="cells" style="--n:2"><span>A 收到 {{pick===2?3:2}} 项</span><span>B 收到 {{pick===2?1:2}} 项</span></div>
    <div class="readout" aria-live="polite">{{pick===2?'错把 B 的两项给了 A，四项的总和仍相同。':'两行均正确，每项恰好归还一次。'}}</div>
    <figcaption>用颜色标出交错的贡献。来源相同、总数相同，不保证返回的第 i 行仍属于原来的第 i 行。</figcaption>
  </figure>
</template>

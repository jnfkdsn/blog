<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const v=ref(0)
const variants=[
 ['双元组','C, Y','tuple(*, *)','out[0]','C[0,1] = −16'],
 ['字典','C, Y','dict(pre: *, post: *)','out["pre"]','C[0,1] = −16'],
 ['次序反转','Y, C','tuple(*, *)','out[0]','Y[0,1] = 0'],
 ['单个张量','Y','*','out','Y[0,1] = 0'],
 ['单元素元组','Y','tuple(*)','out[0]','Y[0,1] = 0']
]
const pick=computed(()=>variants[v.value])
</script>
<template>
<Panel title="从图结果回到一处可以访问的张量">
  <div class="switches"><button v-for="(s,i) in variants" :key="i" :aria-pressed="i===v" @click="v=i">{{s[0]}}</button></div>
  <div aria-live="polite">
    <div class="row"><span>有序叶子</span><b class="mono">[{{pick[1]}}]</b></div>
    <div class="row"><span>树描述</span><b class="mono">{{pick[2]}}</b></div>
    <div class="note">按 <b class="mono">{{pick[3]}}</b> 取得第一片叶子，读第一行第二列。<br>{{pick[4]}}</div>
  </div>
</Panel>
</template>

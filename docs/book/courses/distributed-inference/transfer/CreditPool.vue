<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["超时 · 时刻 1","先到先服务 · 4","允许绕行 · 4","绕行 · 6","结束 · 19"]
const pages=computed(()=>[['A0','A0','A0','空'],['A1','A1','A1','空'],['A1','A1','A1','C'],['A1','A1','A1','空'],['空','空','空','空']][pick.value])
const q=computed(()=>['A1、B、C','B、C、D','B、D','B、D','无'][pick.value])
</script>

<template>
  <figure class="di cp ep" data-demo="CreditPool">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">D 的目标页 · 写入和解码使用同一组页</div>
    <div class="cells" style="--n:4">
      <div v-for="(k,i) in pages" :key="i" :class="k==='空'?'':k==='A0'?'mark':'on'">
        {{k}}<br>{{k==='空'?'可用':k==='A0'?'排空':k==='C'||pick===3?'解码':'写入'}}
      </div>
    </div>
    <div class="state">排队 · {{q}}</div>
    <div class="readout" aria-live="polite">{{['只能使用 1 页，旧写尚未结束。','A1 开始写，C 仍在等待。','A1 开始写，C 已发布。','C 归还 1 页，A1 发布。','四页全部归还。'][pick]}}</div>
    <figcaption>选择不同策略下的瞬间。A0 和 A1 属于同一条逻辑请求，时刻 4 起旧写已排空。</figcaption>
  </figure>
</template>

<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const index=ref(2)
const rows=[
 ['首次交付','旧请求','旧请求','12095 → “ Paris”','客户端收到第一段文本，关闭连接。'],
 ['处理撤销','旧请求','无','不再订阅旧请求','旧请求退出调度。下一次旧确认没有交付。'],
 ['重新提交','新请求','新请求','仍叫 cmpl-repeat','新提示共 33 项，重新占用三张页。'],
 ['迟到确认','旧请求','新请求','交付集合为空','按旧身份查找，没有可写入的接收者。'],
 ['重试结束','新请求','无','198、220、16、13','新请求按长度结束。可分配的 291 页都已归还。']]
const r=computed(()=>rows[index.value])
</script>

<template>
<figure class="ve vc gen rgx" data-demo="DisconnectRoute">
<div class="controls"><button v-for="([s],i) in rows" :key="s" @click="index=i" :aria-pressed="index===i">{{s}}</button></div>
<div class="trace"><b>当前事件</b><span class="slot sel">{{r[1]}}</span></div>
<div class="trace"><b>仍在运行</b><span class="slot">{{r[2]}}</span></div>
<div class="readout" aria-live="polite"><strong>{{r[3]}}</strong><br>{{r[4]}}</div>
<figcaption>两次 HTTP 连接复用了同一外部名称。图中按核心处理事件的顺序选取几个时刻，第一次关闭流由客户端记录。</figcaption>
</figure>
</template>

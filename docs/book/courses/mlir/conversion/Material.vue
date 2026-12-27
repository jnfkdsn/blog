<script setup>
import { ref, computed } from 'vue'
const hold=ref(true), defer=ref(false)
const v=computed(()=>defer.value?'暂存 cast':hold.value?'my.limit':'my.as_int')
</script>

<template>
  <section class="bench">
    <div class="bar"><button :aria-pressed="hold" @click="hold=true">保留旧读者</button><button :aria-pressed="!hold" @click="hold=false">保留旧定义</button></div>
    <div class="bar"><label><input v-model="defer" type="checkbox">推迟物化</label></div>
    <small>只看 @keep 调用之前的第一次分流 · 输入 12</small>
    <div class="path" aria-live="polite"><div>{{ hold?'minsi → i32':'my.limit → range' }} · 7</div>
    <div v-if="!hold" class="focus">↓ {{v}} → i32</div>
    <div class="flow"><div><b>取整数</b><br><span v-if="hold"><span class="focus">{{v}} → range</span><br>my.as_int</span><span v-else>直接用新值</span></div><div><b>传参</b><br>@keep(i32)</div></div></div>
    <div class="result">{{hold?'源物化 · 旧读者还要范围值。':'目标物化 · 新的两个用途共享整数。'}}<small v-if="defer">待补操作尚无执行语义。图中 7 来自分流前的限幅。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.path{text-align:center;padding-top:.6rem}.focus{color:var(--tone);font-weight:600}
</style>

# GLOSSARY.md 格式

`.teaching/GLOSSARY.md` 位于项目根目录的 `.teaching/` 下。它是该 topic 领域术语的精确定义集合——概念的共享词典，确保所有 lessons 和 reference documents 使用一致的语言。一旦创建，所有后续 lesson 都应遵守其中定义。

## 模板

```md
# {Topic} 术语表

### {术语}
{一句话精确定义。可以包含一到两句澄清说明。}

### {另一个术语}
{定义。}
```

## 规则

- **保持精炼。** 每个术语一行定义。这不是百科全书——是快速参考。
- **只收录 domain-specific 术语。** 如果用户已经知道某个通用概念，不必收录。
- **定义先于使用。** 在 lesson 中引入新术语之前，先添加到术语表。
- **遵守术语表。** 所有 lessons 和 reference documents 必须使用术语表中确立的术语，不可自行发明同义词。
- **适时修订。** 随着用户理解加深，术语定义可能需要更新。更新时添加 learning record 记录这一变化。

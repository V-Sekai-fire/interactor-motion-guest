# Writes the text encoder's GGUF (guest/motion/text_encoder.h) from Qwen/Qwen3-Embedding-0.6B and
# ubaada/kimodo-qwen3-0.6b-adapter. Matrices are copied as published (BF16); vectors are widened to F32, which is exact.
# The LoRA is not merged, and the tokenizer's merges are resolved to token ids.
#   elixir tools/convert_text_encoder.exs --base=<dir> --adapter=<dir> --out=<file.gguf> [--tokenizer-only]
defmodule ConvertTextEncoder do
  import Bitwise

  @align 32
  @layers 28
  @lora %{"r" => 32, "lora_alpha" => 64}
  @parts [
    {"self_attn.q_proj", "attn_q"}, {"self_attn.k_proj", "attn_k"}, {"self_attn.v_proj", "attn_v"},
    {"self_attn.o_proj", "attn_output"}, {"mlp.gate_proj", "ffn_gate"}, {"mlp.up_proj", "ffn_up"}, {"mlp.down_proj", "ffn_down"}
  ]
  @norms [
    {"input_layernorm", "attn_norm"}, {"post_attention_layernorm", "ffn_norm"},
    {"self_attn.q_norm", "attn_q_norm"}, {"self_attn.k_norm", "attn_k_norm"}
  ]

  def main(argv) do
    {kv, _, _} = OptionParser.parse(argv, strict: [base: :string, adapter: :string, out: :string, tokenizer_only: :boolean])
    out = kv[:out] || fail("no --out")
    base = kv[:base] || fail("no --base")
    {tokenizer_kv, tables} = tokenizer(json(Path.join(base, "tokenizer.json")))
    {length, scale, weights} =
      if kv[:tokenizer_only], do: {256, 0.0, []}, else: weights(base, kv[:adapter] || fail("no --adapter"))

    meta =
      [{"general.architecture", {:string, "kimodo-qwen3-text"}}, {"general.name", {:string, "Kimodo Qwen3-0.6B text encoder"}},
       {"general.license", {:string, "apache-2.0"}}, {"general.alignment", {:u32, @align}},
       {"kimodo.format_version", {:u32, 1}}, {"kimodo.lora_scale", {:f32, scale}}, {"kimodo.max_length", {:u32, length}}] ++ tokenizer_kv

    write(out, meta, tables ++ weights)
    IO.puts("== #{out}: #{length(tables ++ weights)} tensors, #{File.stat!(out).size} bytes, sha256 #{sha256(out)}")
  end

  # --- weights: {name, type, ggml dims, source} ----------------------------------------------------------------------
  defp weights(base, adapter) do
    config = json(Path.join(adapter, "config.json"))
    for {k, v} <- @lora, config["lora"][k] != v, do: fail("the adapter's lora #{k} is #{inspect(config["lora"][k])}, not #{v}")
    config["pooling"] == "last_token_l2norm" || fail("the adapter pools by #{config["pooling"]}")
    b = safetensors(Path.join(base, "model.safetensors"))
    a = safetensors(Path.join(adapter, "adapter.safetensors"))

    layers =
      for i <- 0..(@layers - 1), layer = "layers.#{i}.", blk = "blk.#{i}.", t <- layer_tensors(layer, blk), do: t

    plan =
      [{b, "embed_tokens.weight", "token_embd.weight"}, {b, "norm.weight", "output_norm.weight"}] ++
        Enum.map(layers, fn {:base, from, to} -> {b, from, to}
                            {:adapter, from, to} -> {a, from, to} end) ++
        for(n <- [0, 1, 4, 5, 8], p <- ["weight", "bias"], do: {a, "projector.net.#{n}.#{p}", "proj.#{n}.#{p}"})

    # Every tensor of both files is used once: a renamed or extra one is an error, not an omission.
    for {file, label} <- [{b, "base"}, {a, "adapter"}] do
      used = for {f, from, _} <- plan, f.path == file.path, do: from
      left = Map.keys(file.tensors) -- used
      left == [] || fail("#{label} tensors not converted: #{Enum.join(Enum.take(left, 5), ", ")}")
    end

    tensors = for {file, from, to} <- plan, do: tensor(file, from, to)
    {config["max_length"], @lora["lora_alpha"] / @lora["r"], tensors}
  end

  defp layer_tensors(layer, blk) do
    for({from, to} <- @norms, do: {:base, "#{layer}#{from}.weight", "#{blk}#{to}.weight"}) ++
      Enum.flat_map(@parts, fn {from, to} ->
        lora = "lora.base_model.model.#{layer}#{from}"
        [{:base, "#{layer}#{from}.weight", "#{blk}#{to}.weight"}, {:adapter, "#{lora}.lora_A.weight", "#{blk}#{to}.lora_a"},
         {:adapter, "#{lora}.lora_B.weight", "#{blk}#{to}.lora_b"}]
      end)
  end

  defp tensor(file, from, to) do
    t = file.tensors[from] || fail("#{file.path} has no #{from}")
    t["dtype"] == "BF16" || fail("#{from} is #{t["dtype"]}, not BF16")
    [lo, hi] = t["data_offsets"]
    source = {:file, file.path, file.data + lo, hi - lo}
    case t["shape"] do
      [n] -> {to, :f32, [n], {:widen, source}}
      shape -> {to, :bf16, Enum.reverse(shape), source}
    end
  end

  defp safetensors(path) do
    {:ok, f} = File.open(path, [:read, :binary])
    <<n::little-64>> = IO.binread(f, 8)
    header = :json.decode(IO.binread(f, n))
    File.close(f)
    %{path: path, data: 8 + n, tensors: Map.delete(header, "__metadata__")}
  end

  # --- tokenizer ------------------------------------------------------------------------------------------------------
  defp tokenizer(json) do
    %{"type" => "NFC"} = json["normalizer"]
    vocab = json["model"]["vocab"]
    id = fn token -> vocab[token] || fail("a merge makes #{inspect(token)}, which is not a token") end

    merges =
      json["model"]["merges"]
      |> Enum.with_index(fn [l, r], rank -> {id.(l), id.(r), rank, id.(l <> r)} end)
      |> Enum.sort()

    special = json["added_tokens"]
    [%{"id" => stop}] = Enum.filter(special, &(&1["content"] == "<|endoftext|>"))
    [_, %{"single" => [_, %{"SpecialToken" => %{"id" => "<|endoftext|>"}}]}] = json["post_processor"]["processors"]

    kv = [{"tokenizer.end", {:u32, stop}}, {"tokenizer.special", {:strings, Enum.map(special, & &1["content"])}},
          {"tokenizer.special_ids", {:i32s, Enum.map(special, & &1["id"])}}]

    chars = for c <- 0..0x10FFFF, c not in 0xD800..0xDFFF, do: c
    pairs = fn r -> Enum.flat_map(r, fn {a, b} -> [a, b] end) end
    letters = ranges(for c <- chars, category(c) == :letter, do: c)
    numbers = ranges(for c <- chars, category(c) == :number, do: c)
    unstable = ranges(unstable(chars))
    {kv,
     [{"tokenizer.bytes", :i32, [256], i32(Enum.map(byte_chars(), id))},
      {"tokenizer.merges", :i32, [4, length(merges)], i32(Enum.flat_map(merges, &Tuple.to_list/1))},
      {"tokenizer.letters", :i32, [2, length(letters)], i32(pairs.(letters))},
      {"tokenizer.numbers", :i32, [2, length(numbers)], i32(pairs.(numbers))},
      {"tokenizer.unstable", :i32, [2, length(unstable)], i32(pairs.(unstable))}]}
  end

  # GPT-2's printable stand-in for each byte.
  defp byte_chars do
    direct = Enum.concat([33..126, 161..172, 174..255])
    {chars, _} = Enum.map_reduce(0..255, 256, fn b, next -> if b in direct, do: {<<b::utf8>>, next}, else: {<<next::utf8>>, next + 1} end)
    chars
  end

  defp category(c) do
    case :unicode_util.lookup(c).category do
      {kind, _} -> kind
      kind -> kind
    end
  end

  # A codepoint NFC replaces, one that can join the codepoint before it, or one with a combining class.
  defp unstable(chars) do
    Enum.reduce(chars, MapSet.new(), fn c, set ->
      s = <<c::utf8>>
      set = if :unicode.characters_to_nfc_binary(s) != s or :unicode_util.lookup(c).ccc != 0, do: MapSet.put(set, c), else: set
      case :unicode.characters_to_nfd_list(s) do
        [_ | [_ | _] = rest] -> Enum.into(rest, set)
        _ -> set
      end
    end)
    |> Enum.sort()
  end

  defp ranges(sorted) do
    Enum.chunk_while(sorted, nil,
      fn c, nil -> {:cont, {c, c}}
         c, {a, b} when c == b + 1 -> {:cont, {a, c}}
         c, r -> {:cont, r, {c, c}} end,
      fn nil -> {:cont, nil}
         r -> {:cont, r, nil} end)
  end

  defp i32(list), do: for(v <- list, into: <<>>, do: <<v::little-signed-32>>)

  # --- GGUF v3 --------------------------------------------------------------------------------------------------------
  @types %{f32: 0, i32: 26, bf16: 30}

  defp write(out, meta, tensors) do
    File.mkdir_p!(Path.dirname(out))
    {infos, _} =
      Enum.map_reduce(tensors, 0, fn {name, type, dims, source}, at ->
        size(source) == Enum.product(dims) * if(type == :bf16, do: 2, else: 4) || fail("#{name}: #{size(source)} bytes for #{inspect(dims)}")
        {[string(name), <<length(dims)::little-32>>, for(d <- dims, do: <<d::little-64>>), <<@types[type]::little-32, at::little-64>>],
         padded(at + size(source))}
      end)
    head = IO.iodata_to_binary(["GGUF", <<3::little-32, length(tensors)::little-64, length(meta)::little-64>>,
                                for({k, v} <- meta, do: [string(k), value(v)]), infos])
    File.open!(out, [:write, :raw, :binary, {:delayed_write, 1 <<< 23, 1000}], fn f ->
      :ok = :file.write(f, pad(head))
      for {_, _, _, source} <- tensors, do: :ok = :file.write(f, pad(read(source)))
    end)
  end

  defp size({:file, _, _, n}), do: n
  defp size({:widen, s}), do: size(s) * 2
  defp size(b) when is_binary(b), do: byte_size(b)

  defp read({:file, path, at, n}) do
    {:ok, f} = :file.open(path, [:read, :raw, :binary])
    {:ok, b} = :file.pread(f, at, n)
    :file.close(f)
    byte_size(b) == n || fail("#{path} is cut short")
    b
  end

  defp read({:widen, s}), do: for(<<v::little-16 <- read(s)>>, into: <<>>, do: <<0::16, v::little-16>>)
  defp read(b), do: b

  defp padded(n), do: div(n + @align - 1, @align) * @align
  defp pad(b), do: [b, <<0::size((padded(byte_size(b)) - byte_size(b)) * 8)>>]
  defp string(s), do: [<<byte_size(s)::little-64>>, s]
  defp value({:u32, v}), do: <<4::little-32, v::little-32>>
  defp value({:f32, v}), do: <<6::little-32, v::little-float-32>>
  defp value({:string, v}), do: [<<8::little-32>>, string(v)]
  defp value({:strings, l}), do: [<<9::little-32, 8::little-32, length(l)::little-64>>, Enum.map(l, &string/1)]
  defp value({:i32s, l}), do: [<<9::little-32, 5::little-32, length(l)::little-64>>, i32(l)]

  defp json(path), do: :json.decode(File.read!(path))
  defp sha256(path), do: File.stream!(path, 1 <<< 20) |> Enum.reduce(:crypto.hash_init(:sha256), &:crypto.hash_update(&2, &1)) |> :crypto.hash_final() |> Base.encode16(case: :lower)

  defp fail(msg) do
    IO.puts(:stderr, "convert_text_encoder: #{msg}")
    System.halt(1)
  end
end

ConvertTextEncoder.main(System.argv())

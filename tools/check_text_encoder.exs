# The text encoder against its reference, on the CPU through tools/motion_native; every check has a control that must fail.
#   elixir tools/check_text_encoder.exs --native=<motion_native> [--model=<kimodo-qwen3-0.6b.gguf>] [--work=<dir>]
# Without --model it converts the pinned tokenizer.json alone and checks tokens; with it, the embeddings too.
# tests/text_encoder/tokens.tsv holds the ids of Hugging Face tokenizers 0.22.1, embeddings.f32 what the adapter's
# kimodo_qwen_encoder.py gives for prompts.txt in F32 with the LoRA unmerged.
defmodule CheckTextEncoder do
  @root Path.expand("..", __DIR__)
  @tests Path.join(@root, "tests/text_encoder")
  @tokenizer "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json"
  @sha256 "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"
  @width 4096
  @tolerance 1.0e-5

  def main(argv) do
    {kv, _, _} = OptionParser.parse(argv, strict: [native: :string, model: :string, work: :string])
    native = Path.expand(kv[:native] || fail("no --native"))
    work = Path.expand(kv[:work] || Path.join(@root, "build/text_encoder"))
    File.mkdir_p!(work)
    model = if kv[:model], do: Path.expand(kv[:model]), else: convert(work)
    results = tokens(native, model, work) ++ if(kv[:model], do: embeddings(native, model, work), else: [])
    failed = Enum.count(results, &(&1 != :ok))
    IO.puts("== #{length(results) - failed} of #{length(results)} checks pass#{unless kv[:model], do: "; embeddings not checked (no --model)"}")
    if failed > 0, do: System.halt(1)
  end

  defp convert(work) do
    path = Path.join(work, "tokenizer.json")
    unless File.exists?(path) and sha256(path) == @sha256, do: run("curl", ["-fsSL", "--retry", "3", "-o", path, @tokenizer])
    sha256(path) == @sha256 || fail("tokenizer.json: sha256 #{sha256(path)}, pinned #{@sha256}")
    out = Path.join(work, "tokenizer.gguf")
    run("elixir", [Path.join(@root, "tools/convert_text_encoder.exs"), "--base=#{work}", "--out=#{out}", "--tokenizer-only"])
    out
  end

  defp tokens(native, model, work) do
    rows = for l <- lines(File.read!(Path.join(@tests, "tokens.tsv"))), do: List.to_tuple(String.split(l, "\t"))
    input = Path.join(work, "prompts.txt")
    File.write!(input, Enum.map(rows, fn {text, _} -> [text, "\n"] end))
    out = run("sh", ["-c", ~s(exec "$0" tokens "$1" < "$2"), native, model, input])
    got = for l <- lines(out), do: if(String.starts_with?(l, "REFUSED"), do: "REFUSED", else: l)
    want = for {_, ids} <- rows, do: ids
    [first | rest] = want
    [check("#{length(rows)} texts give the reference's tokens, or are refused where NFC would change them", same(got, want)),
     check("control: one changed id is refused", refused(same(got, [first <> "0" | rest])))]
  end

  defp embeddings(native, model, work) do
    prompts = lines(File.read!(Path.join(@tests, "prompts.txt")))
    run(native, ["embed", model, work | prompts])
    got = for p <- prompts, do: floats(File.read!(Path.join(work, hd(String.split(p, "=")) <> ".f32")))
    want = File.read!(Path.join(@tests, "embeddings.f32")) |> floats() |> Enum.chunk_every(@width)
    [check("#{length(prompts)} embeddings are the reference's within #{@tolerance}", near(got, want)),
     check("control: another prompt's embedding is refused", refused(near(tl(got) ++ [hd(got)], want)))]
  end

  defp same(a, a) when a != [], do: :ok
  defp same(got, want) do
    {g, w} = Enum.find(Enum.zip(got, want), {"#{length(got)} lines", "#{length(want)} lines"}, fn {g, w} -> g != w end)
    {:error, "#{g} is not #{w}"}
  end

  # Relative L2 error of each embedding.
  defp near(got, want) when length(got) == length(want) do
    worst = Enum.zip_with(got, want, fn g, w ->
      true = length(g) == @width and length(w) == @width
      :math.sqrt(sum(Enum.zip_with(g, w, fn a, b -> (a - b) * (a - b) end)) / sum(Enum.map(w, &(&1 * &1))))
    end) |> Enum.max()
    IO.puts("==   worst relative error #{worst}")
    if worst <= @tolerance, do: :ok, else: {:error, "relative error #{worst}"}
  end

  defp near(got, want), do: {:error, "#{length(got)} embeddings, not #{length(want)}"}

  defp sum(l), do: Enum.sum(l)
  defp floats(b), do: for(<<f::little-float-32 <- b>>, do: f)
  defp lines(s), do: s |> String.trim_trailing("\n") |> String.split("\n")
  defp sha256(path), do: Base.encode16(:crypto.hash(:sha256, File.read!(path)), case: :lower)

  defp refused(:ok), do: {:error, "accepted"}
  defp refused({:error, _}), do: :ok
  defp check(name, :ok), do: (IO.puts("== PASS #{name}"); :ok)
  defp check(name, {:error, why}), do: (IO.puts("== FAIL #{name}: #{why}"); :fail)

  defp run(cmd, args) do
    case System.cmd(cmd, args) do
      {out, 0} -> out
      {out, rc} -> fail("#{cmd} exited #{rc}: #{out}")
    end
  end

  defp fail(msg) do
    IO.puts(:stderr, "check_text_encoder: #{msg}")
    System.halt(1)
  end
end

CheckTextEncoder.main(System.argv())

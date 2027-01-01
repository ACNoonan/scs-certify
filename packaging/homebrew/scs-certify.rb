class ScsCertify < Formula
  desc "Shortest common superstring solver that proves how close to optimal it is"
  homepage "https://github.com/ACNoonan/scs-certify"
  url "https://github.com/ACNoonan/scs-certify/archive/refs/tags/v0.7.2.tar.gz"
  sha256 "acaaedd30ba25872143c341244fa17d8827d8061cf33950cb869ce47ca868113"
  license "MIT"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "."), "--bin", "scs-certify"
  end

  test do
    system "#{bin}/scs-certify", "--self-test"
    output = pipe_output("#{bin}/scs-certify --json", "GATTACA\nTACAGA\nAGATT\n")
    assert_match '"certified_optimal":true', output
    assert_match '"length":10', output
  end
end

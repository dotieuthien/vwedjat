#include "serve/audio_encoder.hpp"

#include "serve/audio.hpp"

#ifdef VWEDJAT_HAS_MP3
#include <lame/lame.h>
#endif
#ifdef VWEDJAT_HAS_OPUS
#include <opus/opus.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace {

class PcmEncoder : public AudioEncoder {
public:
    explicit PcmEncoder(std::string header) : header_(std::move(header)) {}

    std::string encode(const std::vector<float> & pcm) override {
        std::string out = std::move(header_) + encode_pcm16(pcm);
        header_.clear();
        return out;
    }
    std::string finish() override { return encode({}); } // the header, if no audio came

private:
    std::string header_;
};

[[maybe_unused]] std::vector<float> clipped(const std::vector<float> & pcm) {
    std::vector<float> out(pcm.size());
    std::transform(pcm.begin(), pcm.end(), out.begin(), [](float x) { return std::clamp(x, -1.0f, 1.0f); });
    return out;
}

#ifdef VWEDJAT_HAS_MP3

class Mp3Encoder : public AudioEncoder {
public:
    explicit Mp3Encoder(int sample_rate) : lame_(lame_init(), &lame_close) {
        if (!lame_) throw std::runtime_error("mp3: lame_init failed");
        lame_global_flags * g = lame_.get();
        lame_set_num_channels(g, 1);
        lame_set_mode(g, MONO);
        lame_set_in_samplerate(g, sample_rate);
        lame_set_out_samplerate(g, sample_rate);
        lame_set_brate(g, sample_rate >= 32000 ? 96 : 64);
        lame_set_quality(g, 5);
        lame_set_bWriteVbrTag(g, 0); // it is written into the first frame at the end: a stream cannot
        static std::mutex mu;        // lame fills tables of its own here
        std::lock_guard<std::mutex> lock(mu);
        if (lame_init_params(g) < 0) {
            throw std::runtime_error("mp3: cannot encode at " + std::to_string(sample_rate) + " Hz");
        }
    }

    std::string encode(const std::vector<float> & pcm) override {
        const std::vector<float> x = clipped(pcm);
        std::string out(x.size() * 5 / 4 + 7200, '\0'); // lame.h: the worst case
        return taken(std::move(out), [&](unsigned char * data, int size) {
            return lame_encode_buffer_ieee_float(lame_.get(), x.data(), x.data(), int(x.size()), data, size);
        });
    }
    std::string finish() override {
        return taken(std::string(7200, '\0'), [&](unsigned char * data, int size) { return lame_encode_flush(lame_.get(), data, size); });
    }

private:
    template <typename F>
    static std::string taken(std::string out, F && write) {
        const int n = write(reinterpret_cast<unsigned char *>(out.data()), int(out.size()));
        if (n < 0) throw std::runtime_error("mp3: encoding failed (" + std::to_string(n) + ")");
        out.resize(size_t(n));
        return out;
    }

    std::unique_ptr<lame_global_flags, int (*)(lame_global_flags *)> lame_;
};

#endif
#ifdef VWEDJAT_HAS_OPUS

void put_le(std::string & out, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out += char((value >> (8 * i)) & 0xff);
}

// Opus packets of 20 ms in an Ogg file (RFC 3533, RFC 7845)
class OggOpusEncoder : public AudioEncoder {
public:
    explicit OggOpusEncoder(int sample_rate) : rate_(sample_rate), frame_(size_t(sample_rate / 50)), enc_(nullptr, &opus_encoder_destroy) {
        int error = OPUS_OK;
        enc_.reset(opus_encoder_create(sample_rate, 1, OPUS_APPLICATION_AUDIO, &error));
        opus_int32 lookahead = 0;
        if (error != OPUS_OK || opus_encoder_ctl(enc_.get(), OPUS_GET_LOOKAHEAD(&lookahead)) != OPUS_OK) {
            throw std::runtime_error("opus: cannot encode at " + std::to_string(sample_rate) + " Hz: " + opus_strerror(error));
        }
        opus_encoder_ctl(enc_.get(), OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));
        skip_   = lookahead;
        serial_ = std::random_device{}();

        std::string head = "OpusHead";
        put_le(head, 1, 1);                       // version
        put_le(head, 1, 1);                       // channels
        put_le(head, uint64_t(ticks(skip_)), 2);  // samples a player drops at the start
        put_le(head, uint64_t(sample_rate), 4);   // of the input, for information
        put_le(head, 0, 2);                       // gain
        put_le(head, 0, 1);                       // mono or stereo
        add_packet(head);
        write_page(0, kFirst);
        std::string tags = "OpusTags";
        put_le(tags, 7, 4);
        tags += "vwedjat";
        put_le(tags, 0, 4); // comments
        add_packet(tags);
        write_page(0, 0);
    }

    std::string encode(const std::vector<float> & pcm) override {
        const std::vector<float> x = clipped(pcm);
        pending_.insert(pending_.end(), x.begin(), x.end());
        n_in_ += int64_t(pcm.size());
        size_t at = 0;
        for (; at + frame_ <= pending_.size(); at += frame_) encode_frame(pending_.data() + at);
        pending_.erase(pending_.begin(), pending_.begin() + std::ptrdiff_t(at));
        if (!lacing_.empty()) write_page(ticks(n_coded_), 0); // out now, not when a page is full
        return std::exchange(out_, {});
    }

    std::string finish() override {
        // the encoder is skip_ samples late: silence pushes the last of the audio out
        while (n_coded_ < n_in_ + skip_) {
            pending_.resize(frame_, 0.0f);
            encode_frame(pending_.data());
            pending_.clear();
        }
        write_page(ticks(n_in_ + skip_), kLast); // an end before the last packet's: a player cuts the silence
        return std::exchange(out_, {});
    }

private:
    static constexpr int kFirst = 2, kLast = 4; // page flags

    int64_t ticks(int64_t samples) const { return samples * 48000 / rate_; } // Ogg Opus counts at 48 kHz

    void encode_frame(const float * x) {
        std::array<unsigned char, 1500> packet;
        const opus_int32 n = opus_encode_float(enc_.get(), x, int(frame_), packet.data(), opus_int32(packet.size()));
        if (n < 0) throw std::runtime_error(std::string("opus: encoding failed: ") + opus_strerror(n));
        // a page has at most 255 segments, and a second of audio is enough for one
        if (lacing_.size() + size_t(n) / 255 + 1 > 255 || n_packets_ == 50) write_page(ticks(n_coded_), 0);
        add_packet(std::string(reinterpret_cast<const char *>(packet.data()), size_t(n)));
        n_coded_ += int64_t(frame_);
    }

    void add_packet(const std::string & packet) {
        lacing_.append(packet.size() / 255, char(0xff));
        lacing_ += char(packet.size() % 255);
        body_ += packet;
        ++n_packets_;
    }

    // `granule`: ticks at the end of the page's last packet
    void write_page(int64_t granule, int flags) {
        std::string page = "OggS";
        put_le(page, 0, 1);
        put_le(page, uint64_t(flags), 1);
        put_le(page, uint64_t(granule), 8);
        put_le(page, serial_, 4);
        put_le(page, sequence_++, 4);
        put_le(page, 0, 4); // checksum, below
        put_le(page, lacing_.size(), 1);
        page += lacing_ + body_;
        uint32_t crc = 0; // polynomial 0x04c11db7, most significant bit first
        for (const char c : page) {
            crc ^= uint32_t(uint8_t(c)) << 24;
            for (int bit = 0; bit < 8; ++bit) crc = (crc << 1) ^ ((crc >> 31) ? 0x04c11db7u : 0u);
        }
        for (int i = 0; i < 4; ++i) page[size_t(22 + i)] = char((crc >> (8 * i)) & 0xff);
        out_ += page;
        lacing_.clear();
        body_.clear();
        n_packets_ = 0;
    }

    int                rate_;
    size_t             frame_;        // samples of a packet
    std::unique_ptr<OpusEncoder, void (*)(OpusEncoder *)> enc_;
    int64_t            skip_    = 0;  // the encoder's delay, in samples
    int64_t            n_in_    = 0;
    int64_t            n_coded_ = 0;
    std::vector<float> pending_;      // less than a frame
    std::string        lacing_, body_; // of the page being filled
    int                n_packets_ = 0;
    uint32_t           serial_ = 0, sequence_ = 0;
    std::string        out_;
};

#endif

bool one_of(int value, std::initializer_list<int> list) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

} // namespace

const std::vector<std::string> & audio_formats() {
    static const std::vector<std::string> formats = {
        "wav", "pcm",
#ifdef VWEDJAT_HAS_MP3
        "mp3",
#endif
#ifdef VWEDJAT_HAS_OPUS
        "opus",
#endif
    };
    return formats;
}

const char * audio_content_type(const std::string & format) {
    if (format == "pcm")  return "audio/pcm";
    if (format == "mp3")  return "audio/mpeg";
    if (format == "opus") return "audio/ogg";
    return "audio/wav";
}

int encoder_sample_rate(const std::string & format, int sample_rate) {
    if (format == "mp3" && !one_of(sample_rate, {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000})) return 48000;
    if (format == "opus" && !one_of(sample_rate, {8000, 12000, 16000, 24000, 48000})) return 48000;
    return sample_rate;
}

std::unique_ptr<AudioEncoder> make_audio_encoder(const std::string & format, int sample_rate) {
    if (format == "wav") return std::make_unique<PcmEncoder>(wav_stream_header(sample_rate));
    if (format == "pcm") return std::make_unique<PcmEncoder>("");
#ifdef VWEDJAT_HAS_MP3
    if (format == "mp3") return std::make_unique<Mp3Encoder>(sample_rate);
#endif
#ifdef VWEDJAT_HAS_OPUS
    if (format == "opus") return std::make_unique<OggOpusEncoder>(sample_rate);
#endif
    throw std::runtime_error("this build has no encoder for " + format);
}

} // namespace vwedjat

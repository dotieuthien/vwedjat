#pragma once

// The audio formats of /v1/audio/speech, encoded piece by piece while the audio is
// generated. mp3 and opus are there when the build has them (cmake/codecs.cmake).

#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

class AudioEncoder {
public:
    explicit AudioEncoder(int sample_rate) : sample_rate_(sample_rate) {}
    virtual ~AudioEncoder() = default;

    int sample_rate() const { return sample_rate_; } // of the audio it takes

    // The next bytes of the file, after this audio (mono, in [-1, 1]). They can be none:
    // mp3 and opus work on frames of 20 to 72 ms.
    virtual std::string encode(const std::vector<float> & pcm) = 0;
    virtual std::string finish() = 0; // the last bytes

private:
    int sample_rate_;
};

// "wav", "pcm", and of "mp3", "opus" those this build has
const std::vector<std::string> & audio_formats();

// "audio/wav", "audio/pcm", "audio/mpeg", "audio/ogg"
const char * audio_content_type(const std::string & format);

// An encoder for one of audio_formats(). It takes audio at this rate, or at 48000 where the
// format cannot have it (opus at 44100): see its sample_rate(). A WAV starts with
// wav_stream_header(). Throws std::runtime_error.
std::unique_ptr<AudioEncoder> make_audio_encoder(const std::string & format, int sample_rate);

} // namespace vwedjat

#pragma once
#include <cstddef>

namespace rb {
	
	class RingMemory {
		public:
			explicit RingMemory(std::size_t bytes);
			~RingMemory();
			RingMemory(const RingMemory&) = delete;
			RingMemory& operator=(const RingMemory&) = delete;
			RingMemory(RingMemory&& other) noexcept;
			RingMemory& operator=(RingMemory&&) = delete;

			void* host() const { return host_; } // cpu pointer
			void* device() const { return device_; } // gpu pointer
			std::size_t size() const { return bytes_; }

		private:
			void* host_ = nullptr;
			void* device_ = nullptr;
			std::size_t bytes_ = 0;
			
	};

}
